/*
See the LICENSE file for licensing information.

Abstract:
Data model for maintaining the app state and the job queue.
*/

import AppKit
import RealityKit
import SwiftData
import os

private let logger = Logger(subsystem: ObjectCaptureReconstructionApp.subsystem,
                            category: "AppDataModel")

@MainActor @Observable class AppDataModel {
    enum State: Equatable {
        case idle
        case scheduling
        case error
    }

    var state: State = .idle {
        didSet {
            logger.log("State switched to \(String(describing: self.state))")
        }
    }

    let scheduler: JobScheduler

    var alertMessage: String = ""

    /// Whether the job-setup sheet is presented.
    var showingJobSetup = false

    /// Whether the schedule-settings sheet is presented.
    var showingScheduleSettings = false

    /// Draft job being edited in the setup sheet (`nil` when adding a new job).
    var editingJob: ReconstructionJob?

    /// SwiftUI may create this model more than once. Only the first one, at launch, may clean up,
    /// because later the setup sheet can hold frames that no saved job uses yet.
    private static var didRemoveUnusedVideoFrames = false

    init(modelContainerResult: Result<ModelContainer, Error>) {
        var startupPersistenceError: String?

        switch modelContainerResult {
        case .success(let modelContainer):
            scheduler = JobScheduler(store: JobStore(modelContainer: modelContainer))
            scheduler.performLaunchRecovery()
            startupPersistenceError = scheduler.persistenceErrorMessage

        case .failure(let error):
            scheduler = JobScheduler(store: Self.makeFallbackStore())
            startupPersistenceError = "Persistence is unavailable: \(error.localizedDescription)"
        }

        scheduler.loadFromDisk()

        if let persistenceError = startupPersistenceError ?? scheduler.persistenceErrorMessage {
            alertMessage = persistenceError
            state = .error
        } else if !Self.didRemoveUnusedVideoFrames, !Self.isAnotherCopyRunning {
            scheduler.removeUnusedVideoFrames()
        }
        Self.didRemoveUnusedVideoFrames = true
    }
}

private extension AppDataModel {
    /// Another copy of the app shares the same storage, and may have its setup sheet open.
    static var isAnotherCopyRunning: Bool {
        guard let bundleIdentifier = Bundle.main.bundleIdentifier else { return false }
        return NSRunningApplication.runningApplications(withBundleIdentifier: bundleIdentifier).count > 1
    }

    static func makeFallbackStore() -> JobStore {
        do {
            return try JobStore(inMemory: true)
        } catch {
            fatalError("Unable to create fallback in-memory store: \(error)")
        }
    }
}

extension PhotogrammetrySession.Error: @retroactive CustomStringConvertible {
    public var description: String {
        switch self {
        case .invalidImages:
            return "No valid images found in selected folder"
        case .invalidOutput:
            return "Cannot save to selected folder"
        case .insufficientStorage:
            return "Not enough disk space available to begin processing."
        @unknown default:
            logger.warning("Unknown Error case: \(self)")
            return "\(self)"
        }
    }
}

extension PhotogrammetrySession.Configuration.CustomDetailSpecification.TextureFormat: @retroactive Hashable {
    public func hash(into hasher: inout Hasher) {
        switch self {
        case .png: break
        case .jpeg(let compressionQuality):
            hasher.combine(compressionQuality)
        @unknown default:
            fatalError("Unknown texture format: \(self)")
        }
    }
}
