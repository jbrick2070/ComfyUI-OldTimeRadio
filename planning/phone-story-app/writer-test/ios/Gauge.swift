// How the phone is holding up: its heat, and the memory the app takes.
import Foundation

/// iOS slows a hot phone down, and then closes apps. Work stops for breath before that.
enum Heat {
    static var critical: Bool { ProcessInfo.processInfo.thermalState == .critical }
    static func cool() async { while critical, !Task.isCancelled { try? await Task.sleep(for: .seconds(2)) } }
}

/// How much memory the app is using now, in MB, the way iOS counts it.
func memoryMB(peak: Bool = false) -> Int {
    var info = task_vm_info_data_t(), count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    let ok = withUnsafeMutablePointer(to: &info) { p in
        p.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count) }
    }
    return ok == KERN_SUCCESS ? Int((peak ? UInt64(max(0, info.ledger_phys_footprint_peak)) : info.phys_footprint) / 1_048_576) : -1
}
