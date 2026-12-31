import SwiftData
import XCTest
@testable import Object_Capture_Reconstruction

@MainActor
final class VideoFrameStorageTests: XCTestCase {
    private var storage: VideoFrameStorage!
    private var scheduler: JobScheduler!

    override func setUp() async throws {
        storage = .temporary()
        scheduler = JobScheduler(store: try JobStore(inMemory: true), videoFrameStorage: storage)
    }

    override func tearDown() async throws {
        try? FileManager.default.removeItem(at: storage.directory)
    }

    func testStandardStorageIsNotTemporary() {
        let path = VideoFrameStorage.standard.directory.path
        XCTAssertTrue(path.hasPrefix(URL.applicationSupportDirectory.path), path)
        XCTAssertFalse(path.hasPrefix(FileManager.default.temporaryDirectory.path), path)
    }

    func testRemovingAJobDeletesItsFrames() throws {
        let removed = try addJob()
        let kept = try addJob()

        scheduler.removeJob(removed)

        XCTAssertFalse(exists(removed.imageFolder))
        XCTAssertTrue(exists(kept.imageFolder))

        scheduler.removeJobs(at: IndexSet(integer: 0))
        XCTAssertFalse(exists(kept.imageFolder))
    }

    func testFramesSharedByTwoJobsStayUntilBothAreRemoved() throws {
        let first = try addJob()
        let second = try addJob(folder: first.imageFolder)

        scheduler.removeJob(first)
        XCTAssertTrue(exists(first.imageFolder))

        scheduler.removeJob(second)
        XCTAssertFalse(exists(first.imageFolder))
    }

    func testRemovingAJobKeepsAFolderChosenByTheUser() throws {
        let userFolder = try VideoFrameStorage.temporary().makeFolder()
        defer { try? FileManager.default.removeItem(at: userFolder.deletingLastPathComponent()) }

        scheduler.removeJob(try addJob(folder: userFolder))

        XCTAssertTrue(exists(userFolder))
    }

    func testChangingTheInputDeletesThePreviousFrames() throws {
        var job = try addJob()
        let previousFolder = job.imageFolder

        job.modelName = "Renamed"
        scheduler.updateJob(job)
        XCTAssertTrue(exists(previousFolder))

        job.imageFolder = try storage.makeFolder()
        scheduler.updateJob(job)
        XCTAssertFalse(exists(previousFolder))
        XCTAssertTrue(exists(job.imageFolder))
    }

    func testOnlyACompletedJobLosesItsFrames() throws {
        for status in JobStatus.allCases {
            let job = try addJob(status: status)
            scheduler.removeVideoFramesIfUnused(in: job.imageFolder)
            XCTAssertEqual(exists(job.imageFolder), status != .completed, status.rawValue)
        }
    }

    func testRunningAJobToCompletionDeletesItsFrames() async throws {
        // A job whose only output already exists completes without a photogrammetry session.
        let modelFolder = storage.directory.appending(path: "Models", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: modelFolder, withIntermediateDirectories: true)
        var job = ReconstructionJob(
            imageFolder: try storage.makeFolder(), modelFolder: modelFolder, modelName: "Rock"
        )
        let output = job.outputURL(for: .medium)
        try Data("done".utf8).write(to: output)
        job.markOutputCompleted(at: output)
        scheduler.addJob(job)

        scheduler.start()
        for _ in 0..<100 where scheduler.isRunning {
            try await Task.sleep(for: .milliseconds(20))
        }

        XCTAssertEqual(scheduler.jobs.first?.status, .completed)
        XCTAssertFalse(exists(job.imageFolder))
        XCTAssertTrue(exists(output))
    }

    func testFramesOfACompletedJobStayWhileItIsBeingEdited() throws {
        let job = try addJob(status: .completed)

        scheduler.inputFolderBeingEdited = job.imageFolder
        scheduler.removeVideoFramesIfUnused(in: job.imageFolder)
        XCTAssertTrue(exists(job.imageFolder))

        scheduler.inputFolderBeingEdited = nil
        scheduler.removeVideoFramesIfUnused(in: job.imageFolder)
        XCTAssertFalse(exists(job.imageFolder))
    }

    func testLaunchCleanupKeepsOnlyFramesOfReloadedJobs() throws {
        let container = try JobStore.makeModelContainer(inMemory: true)
        let pending = try makeJob()
        let completed = try makeJob(status: .completed)
        let abandoned = try storage.makeFolder()
        JobStore(modelContainer: container).saveJobs([pending, completed])

        // Reload from the store, so the folders come from resolved bookmarks as they do at launch.
        let relaunched = JobScheduler(store: JobStore(modelContainer: container), videoFrameStorage: storage)
        relaunched.loadFromDisk()
        relaunched.removeUnusedVideoFrames()

        XCTAssertTrue(exists(pending.imageFolder))
        XCTAssertFalse(exists(completed.imageFolder))
        XCTAssertFalse(exists(abandoned))
    }

    // MARK: - Helpers

    private func addJob(folder: URL? = nil, status: JobStatus = .pending) throws -> ReconstructionJob {
        let job = try makeJob(folder: folder, status: status)
        scheduler.addJob(job)
        return job
    }

    private func makeJob(folder: URL? = nil, status: JobStatus = .pending) throws -> ReconstructionJob {
        ReconstructionJob(
            imageFolder: try folder ?? storage.makeFolder(),
            modelFolder: URL(fileURLWithPath: "/tmp/models"),
            modelName: "Rock",
            status: status
        )
    }

    private func exists(_ url: URL) -> Bool {
        FileManager.default.fileExists(atPath: url.path)
    }
}

extension VideoFrameStorage {
    /// Keeps test frames out of the app's real data folder.
    static func temporary() -> VideoFrameStorage {
        VideoFrameStorage(directory: FileManager.default.temporaryDirectory
            .appending(path: "VideoFrames-\(UUID().uuidString)", directoryHint: .isDirectory))
    }
}
