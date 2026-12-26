// Who has the speaker. One thing plays at a time: whoever starts makes the last one pause, and a call, an alarm or unplugged headphones pause it too.
import AVFoundation

@MainActor enum Air {
    private static var now: (who: ObjectIdentifier, pause: () -> Void)?
    private static var listening = false

    static func take(_ who: AnyObject, pause: @escaping () -> Void) throws {
        let id = ObjectIdentifier(who)
        if let now, now.who != id { now.pause() }
        listen()
        try AVAudioSession.sharedInstance().setCategory(.playback)
        try AVAudioSession.sharedInstance().setActive(true)
        now = (id, pause)
    }
    /// Done with it for now. A moment later, music from another app may go on, unless something here has started again.
    static func leave(_ who: AnyObject) {
        guard now?.who == ObjectIdentifier(who) else { return }
        now = nil
        Task { try? await Task.sleep(for: .seconds(0.6)); if now == nil { try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation) } }
    }
    private static func listen() {
        guard !listening else { return }
        listening = true
        let center = NotificationCenter.default
        center.addObserver(forName: AVAudioSession.interruptionNotification, object: nil, queue: .main) { note in
            let kind = note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt
            if kind == AVAudioSession.InterruptionType.began.rawValue { MainActor.assumeIsolated { now?.pause() } }
        }
        center.addObserver(forName: AVAudioSession.routeChangeNotification, object: nil, queue: .main) { note in
            let why = note.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt
            if why == AVAudioSession.RouteChangeReason.oldDeviceUnavailable.rawValue { MainActor.assumeIsolated { now?.pause() } }
        }
    }
}

/// Knows when a sound reached its own end, which is not the same as having been stopped.
final class Finish: NSObject, AVAudioPlayerDelegate, @unchecked Sendable {   // the player calls it on the thread it was started from
    private(set) var done = false
    func reset() { done = false }
    func audioPlayerDidFinishPlaying(_ player: AVAudioPlayer, successfully flag: Bool) { done = true }
}
