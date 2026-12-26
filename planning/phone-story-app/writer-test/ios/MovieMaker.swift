// Writes a show to a movie file: the same projector as the screen, one picture at a time, beside the show's own sound.
import AVFoundation

enum MovieMaker {
    private struct Bench: @unchecked Sendable { let writer: AVAssetWriter, reader: AVAssetReader, heard: AVAssetReaderTrackOutput, seen: AVAssetWriterInput, said: AVAssetWriterInput, pages: AVAssetWriterInputPixelBufferAdaptor }
    struct Trouble: LocalizedError { let words: String; var errorDescription: String? { words } }

    /// Makes `file`, all at once or not at all. `length` nil: the whole show. Cancel the task to stop it.
    static func make(_ show: Showing, looks: Looks = .shared, sound: URL, to file: URL, length: Double? = nil, captions: Bool, height: Int? = nil, progress: @escaping @Sendable (Double) -> Void = { _ in }) async throws {
        let full = show.reel.shape.size, scale = Double(height ?? full.height) / Double(full.height), w = Int(Double(full.width) * scale) / 2 * 2, h = Int(Double(full.height) * scale) / 2 * 2
        let seconds = min(length ?? show.reel.seconds, show.reel.seconds), frames = Int(seconds * Double(Reel.rate)), next = file.deletingLastPathComponent().appending(path: "next \(UUID()).mp4")
        defer { try? FileManager.default.removeItem(at: next) }

        let asset = AVURLAsset(url: sound)
        guard let track = try await asset.loadTracks(withMediaType: .audio).first else { throw Trouble(words: "The show's sound could not be read.") }
        let reader = try AVAssetReader(asset: asset)
        reader.timeRange = CMTimeRange(start: .zero, duration: CMTime(seconds: seconds, preferredTimescale: 48000))
        let heard = AVAssetReaderTrackOutput(track: track, outputSettings: [AVFormatIDKey: kAudioFormatLinearPCM, AVLinearPCMBitDepthKey: 16, AVLinearPCMIsFloatKey: false, AVLinearPCMIsBigEndianKey: false, AVLinearPCMIsNonInterleaved: false, AVSampleRateKey: 48000, AVNumberOfChannelsKey: 2])
        reader.add(heard)

        let writer = try AVAssetWriter(outputURL: next, fileType: .mp4)
        writer.shouldOptimizeForNetworkUse = true
        writer.metadata = [(AVMetadataIdentifier.commonIdentifierTitle, show.title), (.commonIdentifierSoftware, Release.line), (.commonIdentifierDescription, "Made with AI")].map { key, value in
            let one = AVMutableMetadataItem(); one.identifier = key; one.value = value as NSString; one.extendedLanguageTag = "und"; return one
        }
        let color = [AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_709_2, AVVideoTransferFunctionKey: AVVideoTransferFunction_ITU_R_709_2, AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_709_2]
        let seen = AVAssetWriterInput(mediaType: .video, outputSettings: [AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: w, AVVideoHeightKey: h, AVVideoColorPropertiesKey: color,
            AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: w * h * 3, AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel]])
        let said = AVAssetWriterInput(mediaType: .audio, outputSettings: [AVFormatIDKey: kAudioFormatMPEG4AAC, AVSampleRateKey: 48000, AVNumberOfChannelsKey: 2, AVEncoderBitRateKey: 160_000])
        let pages = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: seen, sourcePixelBufferAttributes: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA, kCVPixelBufferWidthKey as String: w, kCVPixelBufferHeightKey as String: h, kCVPixelBufferIOSurfacePropertiesKey as String: [String: String]()])
        seen.expectsMediaDataInRealTime = false; said.expectsMediaDataInRealTime = false
        writer.add(seen); writer.add(said)
        guard reader.startReading(), writer.startWriting() else { throw writer.error ?? reader.error ?? Trouble(words: "The movie could not be started.") }
        writer.startSession(atSourceTime: .zero)

        // Each of these is used by one of the two tasks below, or only asked how it is doing, so sharing them is safe.
        let bench = Bench(writer: writer, reader: reader, heard: heard, seen: seen, said: said, pages: pages)
        /// Waits until the file can take more of this kind.
        @Sendable func room(_ part: KeyPath<Bench, AVAssetWriterInput> & Sendable) async throws {
            while !bench[keyPath: part].isReadyForMoreMediaData { try Task.checkCancellation(); if bench.writer.status != .writing { throw bench.writer.error ?? Trouble(words: "The movie stopped being written.") }; try await Task.sleep(for: .milliseconds(3)) }
        }
        do {
            // Both at once: the file takes a little of each in turn, and either one alone would wait forever for the other.
            try await withThrowingTaskGroup(of: Void.self) { both in
            both.addTask {
                while true { try await room(\.said); guard let some = bench.heard.copyNextSampleBuffer() else { break }; guard bench.said.append(some) else { throw bench.writer.error ?? Trouble(words: "The sound could not be written.") } }
                if bench.reader.status == .failed { throw bench.reader.error ?? Trouble(words: "The show's sound could not be read.") }
                bench.said.markAsFinished()
            }
            both.addTask {
                let projector = Projector(show, looks: looks)
                for n in 0..<frames {
                    try Task.checkCancellation(); try await room(\.seen)
                    let time = Double(n) / Double(Reel.rate)
                    projector.ready(at: time)
                    try autoreleasepool {
                        var page: CVPixelBuffer?
                        guard let pool = bench.pages.pixelBufferPool, CVPixelBufferPoolCreatePixelBuffer(nil, pool, &page) == kCVReturnSuccess, let page else { throw bench.writer.error ?? Trouble(words: "There was no room for the next picture.") }
                        for (key, tag) in [(kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_709_2), (kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_sRGB), (kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_709_2)] { CVBufferSetAttachment(page, key, tag, .shouldPropagate) }
                        CVPixelBufferLockBaseAddress(page, [])
                        defer { CVPixelBufferUnlockBaseAddress(page, []) }
                        guard let c = Projector.context(w, h, into: CVPixelBufferGetBaseAddress(page), row: CVPixelBufferGetBytesPerRow(page)) else { throw Trouble(words: "The next picture could not be drawn.") }
                        projector.draw(c, CGSize(width: w, height: h), at: time, captions: captions); c.flush()
                        guard bench.pages.append(page, withPresentationTime: CMTime(value: CMTimeValue(n), timescale: CMTimeScale(Reel.rate))) else { throw bench.writer.error ?? Trouble(words: "The next picture could not be written.") }
                    }
                    if n % 15 == 0 { while ProcessInfo.processInfo.thermalState == .critical { try await Task.sleep(for: .seconds(2)) } }   // a phone this hot is about to close apps
                    if n % 15 == 0 { progress(Double(n) / Double(max(1, frames))) }
                }
                bench.seen.markAsFinished()
            }
            for try await _ in both {}   // whichever fails first stops the other
            }
        } catch { reader.cancelReading(); writer.cancelWriting(); throw error }
        writer.endSession(atSourceTime: CMTime(value: CMTimeValue(frames), timescale: CMTimeScale(Reel.rate)))
        await writer.finishWriting()
        guard writer.status == .completed else { throw writer.error ?? Trouble(words: "The movie could not be finished.") }
        _ = try FileManager.default.replaceItemAt(file, withItemAt: next)
        progress(1)
    }
}
