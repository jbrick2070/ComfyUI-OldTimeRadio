// Writes sound to files the rest of the app can read.
import AVFoundation

enum PhoneVoices { static let rate = 24_000.0 }   // how many samples a second Kokoro speaks in

/// Where a sound is put together before the shelf keeps it. iOS may empty it when the app is closed.
extension URL { static let desk = URL.temporaryDirectory }

func saveShow(_ show: [Float], as name: String) throws {
    let out = URL.desk.appending(path: name)
    try? FileManager.default.removeItem(at: out)
    let settings: [String: Any] = [AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: PhoneVoices.rate, AVNumberOfChannelsKey: 1, AVLinearPCMBitDepthKey: 16, AVLinearPCMIsFloatKey: false]
    let file = try AVAudioFile(forWriting: out, settings: settings)
    let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(show.count))!
    buffer.frameLength = buffer.frameCapacity
    show.withUnsafeBufferPointer { buffer.floatChannelData![0].update(from: $0.baseAddress!, count: show.count) }
    try file.write(from: buffer)
}

/// The finished show, in stereo at 48 kHz.
func saveStereo(_ show: Clip, as name: String) throws {
    let out = URL.desk.appending(path: name)
    try? FileManager.default.removeItem(at: out)
    let settings: [String: Any] = [AVFormatIDKey: kAudioFormatLinearPCM, AVSampleRateKey: 48000.0, AVNumberOfChannelsKey: 2, AVLinearPCMBitDepthKey: 16, AVLinearPCMIsFloatKey: false]
    let file = try AVAudioFile(forWriting: out, settings: settings)
    let buffer = AVAudioPCMBuffer(pcmFormat: file.processingFormat, frameCapacity: AVAudioFrameCount(show.left.count))!
    buffer.frameLength = buffer.frameCapacity
    for (side, samples) in [show.left, show.right].enumerated() {
        samples.withUnsafeBufferPointer { buffer.floatChannelData![side].update(from: $0.baseAddress!, count: samples.count) }
    }
    try file.write(from: buffer)
}
