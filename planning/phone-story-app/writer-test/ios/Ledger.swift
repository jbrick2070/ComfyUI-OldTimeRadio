// The whole record of a finished show: the Script is what was written, the cues are when each row is heard,
// and the SoundSheet is what the makers really did. Pictures and video may trust all three, because `Ledger.fault` checks them.
import Foundation

/// What the voices, the sound effects and the band did with a script. Written by Studio, and written again when the music changes.
struct SoundSheet: Codable, Equatable, Sendable {
    var voices: [String: String] = [:]   // each speaker's Kokoro voice, the announcer's too
    var music = ""                       // the Score.Style that was really played
    var rooms: [String] = []             // the sound of each scene's place; Effects.off when it was left out on purpose
    var note = ""                        // what the writer could not get right, "" when all is well
    var fault = ""                       // what `Ledger.fault` found, "" when the record is whole
    var mix = UUID()                     // which mix this record belongs to, so words and sound cannot be from two different ones
}

extension Script {
    /// Every row in the order it is heard, with its act: 0 opens the show, then each scene, and 5 closes it.
    var performed: [(row: ScriptRow, act: Int)] {
        [(ScriptRow(speaker: Self.announcer, text: opening), 0)] + scenes.enumerated().flatMap { n, scene in scene.rows.map { ($0, n + 1) } } + [(ScriptRow(speaker: Self.announcer, text: closing), 5)]
    }
}

enum Ledger {
    /// The first thing missing or wrong in a finished show's record, in words, or nil when it is whole.
    static func fault(_ script: Script, _ cues: [Cue], _ sheet: SoundSheet, seconds: Double) -> String? {
        if let fault = script.fault { return fault }
        let rows = script.performed
        if rows.count != cues.count { return "The script has \(rows.count) rows and the sound has \(cues.count)." }
        for (n, (want, cue)) in zip(rows, cues).enumerated() {
            let which = "Row \(n + 1)"
            if want.row.speaker != cue.who || want.row.text != cue.text || want.act != cue.act { return "\(which) is not what the script says." }
            if !(cue.end > cue.start) || cue.start < 0 || cue.end > seconds + 0.1 { return "\(which) has no time in the show." }
            if n > 0, cue.start < cues[n - 1].end - 0.01 { return "\(which) starts before the last one ends." }
            if cue.take == nil { return "\(which) does not say where its recording is." }
            if cue.who.isEmpty != (cue.effect != nil) { return "\(which) does not say what became of its sound." }
            if !cue.who.isEmpty, cue.sounds.isEmpty, cue.missed != true { return "\(which) has no voice and does not say so." }
            if !cue.who.isEmpty, sheet.voices[cue.who] == nil { return "\(cue.who) has no voice." }
        }
        let used = Set(rows.map(\.row.speaker)).compactMap { sheet.voices[$0] }
        if used.count <= 12, Set(used).count != used.count { return "Two people share a voice." }
        if sheet.music.isEmpty { return "The music is not named." }
        if sheet.rooms.count != script.scenes.count || sheet.rooms.contains("") { return "A scene does not say how its place sounds." }
        if let who = script.cast.first(where: { $0.look == nil }) { return "\(who.name) has no look." }
        if let n = script.scenes.firstIndex(where: { $0.picture.isEmpty }) { return "Scene \(n + 1) has no picture." }
        return nil
    }
}
