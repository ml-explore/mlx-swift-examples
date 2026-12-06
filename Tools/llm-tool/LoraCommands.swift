// Copyright © 2024 Apple Inc.

import ArgumentParser
import Foundation
import Hub
import HuggingFace
import MLX
import MLXHuggingFace
import MLXLLM
import MLXLMCommon
import MLXNN
import MLXOptimizers
import Tokenizers

struct LoRACommand: AsyncParsableCommand {

    static let configuration = CommandConfiguration(
        commandName: "lora",
        abstract: "LoRA commands",
        subcommands: [
            LoRATrainCommand.self, LoRAFuseCommand.self, LoRATestCommand.self, LoRAEvalCommand.self,
        ]
    )
}

private let defaultModel = MLXLLM.LLMRegistry.mistral7B4bit.name

/// Common arguments for loading a LoRA model with adapter weights
struct LoRAModelArguments: ParsableArguments, Sendable {

    enum AdapterUse: Sendable {
        case train
        case resume
        case evaluate
        case fuse
    }

    @OptionGroup var args: ModelArguments

    @Option(name: .long, help: "Save/load path for the trained adapter weights")
    public var adapter: URL = URL(filePath: "adapters.safetensors")

    @Option(name: .long, help: "Number of layers to fine-tune")
    public var loraLayers = 16

    private var adapterIsDirectory: Bool {
        var isDirectory: ObjCBool = false
        FileManager.default.fileExists(atPath: adapter.path, isDirectory: &isDirectory)
        return isDirectory.boolValue
    }

    var adapterWeightsURL: URL {
        adapterIsDirectory ? adapter.appending(component: "adapters.safetensors") : adapter
    }

    private func loadAdapter(configuration: LoRAConfiguration) throws -> LoRAContainer {
        let modelAdapter: LoRAContainer
        if adapterIsDirectory {
            modelAdapter = try LoRAContainer.from(directory: adapter)
        } else {
            let weights = try MLX.loadArrays(url: adapter)
            modelAdapter = LoRAContainer(
                configuration: configuration, parameters: ModuleParameters.unflattened(weights))
        }
        guard !modelAdapter.parameters.flattened().isEmpty else {
            throw ValidationError("No adapter weights found in \(adapter.path).")
        }
        return modelAdapter
    }

    /// Load the model with fresh, saved, or fused LoRA weights as requested.
    func load(
        _ use: AdapterUse,
        defaultModel: String = defaultModel,
        modelFactory: any ModelFactory = LLMModelFactory.shared
    ) async throws -> ModelContainer {
        if case .train = use {
            if adapterIsDirectory {
                throw ValidationError("Training a new adapter requires a weights file path.")
            }
        } else if !FileManager.default.fileExists(atPath: adapter.path) {
            throw ValidationError("Adapter not found at \(adapter.path).")
        }
        let modelContainer = try await args.load(
            defaultModel: defaultModel, modelFactory: modelFactory)
        let configuration = LoRAConfiguration(numLayers: loraLayers)
        try await modelContainer.perform { context in
            switch use {
            case .train:
                _ = try LoRAContainer.from(model: context.model, configuration: configuration)
            case .resume, .evaluate:
                let modelAdapter = try loadAdapter(configuration: configuration)
                context.model.freeze()
                try context.model.load(adapter: modelAdapter)
                if case .evaluate = use {
                    context.model.train(false)
                }
            case .fuse:
                let modelAdapter = try loadAdapter(configuration: configuration)
                try context.model.fuse(with: modelAdapter)
            }
        }
        return modelContainer
    }

    func describe(model: Module) {
        let totalParameterCount = model.numParameters()
        let trainableParameterCount = model.trainableParameters()
            .flattenedValues().map { $0.size }.reduce(0, +)

        print("Model: \(args.model ?? defaultModel)")
        print("Total parameters: \((totalParameterCount / 1_000_000).formatted())M")
        print(
            "Trainable parameters: \((Float(trainableParameterCount) / 1_000_000).formatted(.number.precision(.significantDigits(1 ..< 4))))M"
        )

    }
}

struct LoRATrainCommand: AsyncParsableCommand {

    static let configuration = CommandConfiguration(
        commandName: "train",
        abstract: "LoRA training"
    )

    @OptionGroup var args: LoRAModelArguments
    @OptionGroup var memory: MemoryArguments

    @Flag(help: "Resume training with the given adapter file")
    public var resume = false

    @Option(name: .long, help: "Directory with {train, valid, test}.{jsonl,txt} files")
    public var data: URL = URL(filePath: "data")

    @Option(name: .long, help: "Learning rate for the optimizer")
    public var learningRate: Float = 1e-5

    @Option(name: .long, help: "Number of dataset items to evaluate per iteration (batch)")
    public var batchSize = 4

    @Option(name: .long, help: "Number iterations to train for")
    public var iterations = 1000

    @Option(name: .long, help: "Number of iterations between loss reporting")
    public var stepsPerReport = 10

    @Option(name: .long, help: "Number of iterations between validations")
    public var stepsPerEval = 100

    @Option(name: .long, help: "Number of validation batches, 0 uses the entire set")
    public var validationBatches = 10

    @Option(name: .long, help: "Number of iterations between checkpointing the adapter weights")
    public var saveEvery = 100

    func parameters(adapterURL: URL) -> LoRATrain.Parameters {
        var p = LoRATrain.Parameters()
        p.batchSize = self.batchSize
        p.iterations = self.iterations
        p.stepsPerReport = self.stepsPerReport
        p.stepsPerEval = self.stepsPerEval
        p.validationBatches = self.validationBatches
        p.saveEvery = self.saveEvery
        p.adapterURL = adapterURL
        return p
    }

    @MainActor
    mutating func run() async throws {
        let modelContainer = try await args.load(resume ? .resume : .train)
        let weightsURL = args.adapterWeightsURL
        await modelContainer.perform { [args] context in
            args.describe(model: context.model)
        }

        memory.start()

        if resume {
            print("Loading pretrained adapters from \(args.adapter.path())")
        }

        // load the train/validation data
        let train = try loadLoRAData(directory: data, name: "train")
        let valid = try loadLoRAData(directory: data, name: "valid")

        if train.isEmpty {
            fatalError("Training set is empty: \(data.path()))")
        }
        if valid.isEmpty {
            fatalError("Validation set is empty: \(data.path()))")
        }

        // train
        let parameters = parameters(adapterURL: weightsURL)
        try await modelContainer.perform { [parameters, learningRate] context in
            let optimizer = Adam(learningRate: learningRate)
            try LoRATrain.train(
                model: context.model, train: train, validate: valid, optimizer: optimizer,
                tokenizer: context.tokenizer,
                parameters: parameters
            ) { progress in
                print(progress)
                return .more
            }
            try LoRATrain.saveLoRAWeights(model: context.model, url: weightsURL)
        }
    }
}

struct LoRAFuseCommand: AsyncParsableCommand {

    static let configuration = CommandConfiguration(
        commandName: "fuse",
        abstract: "Fuse lora adapter weights back in to original model"
    )

    @OptionGroup var args: LoRAModelArguments

    @Flag(name: .long, help: "De-quantize QuantizedLinear layers back into Linear")
    var deQuantize = false

    @Option(name: .long, help: "Hub ID (mlx-community/mistral-lora) or path (/tmp/mistral-lora)")
    var output: String

    @MainActor
    mutating func run() async throws {
        let outputURL: URL
        if output.hasPrefix("/") {
            outputURL = URL(filePath: output)
        } else {
            let cache =
                if let download = args.args.download {
                    HubCache(cacheDirectory: download)
                } else {
                    HubCache.default
                }

            let parts = output.components(separatedBy: "/")
            guard parts.count == 2 else {
                fatalError("output must be org/name, e.g. mlx-community/mistral-lora: \(output)")
            }
            let repo = Repo.ID(namespace: parts[0], name: parts[1])
            outputURL = cache.repoDirectory(repo: repo, kind: .model)
        }

        let modelContainer = try await args.load(.fuse)

        let resolved = try await resolve(
            configuration: modelContainer.configuration,
            from: args.args.downloader,
            useLatest: false, progressHandler: { _ in })

        // make the new directory and copy files from source model
        try FileManager.default.createDirectory(at: outputURL, withIntermediateDirectories: true)
        let inputURL = resolved.modelDirectory
        let enumerator = FileManager.default.enumerator(
            at: inputURL, includingPropertiesForKeys: nil)!
        for url in enumerator.allObjects.compactMap({ $0 as? URL }) {
            // copy everything except the model weights -- we will write out the fused one below
            if url.pathExtension == "safetensors" {
                continue
            }

            try FileManager.default.copyItem(
                at: url, to: outputURL.appending(component: url.lastPathComponent))
        }

        // write them back out
        try await modelContainer.perform { context in
            let weights = Dictionary(uniqueKeysWithValues: context.model.parameters().flattened())
            try save(arrays: weights, url: outputURL.appending(component: "weights.safetensors"))
        }

        print("Fused weights written to \(outputURL.path())")
        print("Use with:\n\tllm-tool eval --model \(output)")
    }

}

struct LoRATestCommand: AsyncParsableCommand {

    static let configuration = CommandConfiguration(
        commandName: "test",
        abstract: "LoRA testing"
    )

    @OptionGroup var args: LoRAModelArguments
    @OptionGroup var memory: MemoryArguments

    @Option(name: .long, help: "Directory with {train, valid, test}.{jsonl,txt} files")
    public var data: URL = URL(filePath: "data")

    @Option(name: .long, help: "Minibatch size")
    public var batchSize = 4

    @MainActor
    mutating func run() async throws {
        let modelContainer = try await args.load(.evaluate)
        await modelContainer.perform { [args] context in
            args.describe(model: context.model)
        }

        memory.start()

        let test = try loadLoRAData(directory: data, name: "test")
        let loss = await modelContainer.perform { [batchSize] context in
            LoRATrain.evaluate(
                model: context.model, dataset: test,
                tokenizer: context.tokenizer, batchSize: batchSize,
                batchCount: 0)
        }

        print("Test loss \(loss.formatted()), ppl \(exp(loss).formatted())")
    }

}

struct LoRAEvalCommand: AsyncParsableCommand {

    static let configuration = CommandConfiguration(
        commandName: "eval",
        abstract: "LoRA evaluation"
    )

    @OptionGroup var args: LoRAModelArguments
    @OptionGroup var memory: MemoryArguments
    @OptionGroup var generate: GenerateArguments
    @OptionGroup var prompt: PromptArguments

    @MainActor
    mutating func run() async throws {
        let modelContainer = try await args.load(.evaluate)
        await modelContainer.perform { [args] context in
            args.describe(model: context.model)
        }

        memory.start()

        let defaultPrompt = await modelContainer.configuration.defaultPrompt
        let prompt = prompt.prompt ?? defaultPrompt

        if !generate.quiet {
            print("Starting generation ...")
            print(prompt, terminator: "")
        }

        // generate and print the result
        let (result, _) = try await modelContainer.perform { [generate] context in
            let input = try await context.processor.prepare(input: .init(prompt: prompt))
            return try await generate.generate(input: input, context: context)
        }

        if !generate.quiet {
            print("------")
            print(result.summary())

            memory.reportMemoryStatistics()
        }
    }
}
