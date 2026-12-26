// Where the Watch screen puts things: one plan for each way an iPhone Duo can be held, and for every other screen. Only numbers, so the Mac checks can test it.
import CoreGraphics

enum Fold: Equatable {
    case phone                                  // the picture with its buttons above and below
    case turned                                 // a phone on its side: the picture fills it, and the buttons come and go
    case pocket                                 // a Duo that is closed: poster, the line being said, buttons
    case laptop(top: CGFloat, gap: CGFloat)     // half open and standing: the picture above the fold, everything to touch below it
    case book(left: CGFloat, gap: CGFloat)      // half open like a book: the picture on one page, the script on the other
    case spread(left: CGFloat)                  // flat, wide and big: the picture with the script beside it
    case tower                                  // flat, tall and big: the picture with the script under it

    /// `size` is the room for buttons and words, and `whole` is the full screen around it: a closed Duo keeps a wide strip on one side for its clock and camera.
    /// `crease` is the part of `size` the fold takes, and nothing while the phone is flat or has no fold.
    static func plan(_ size: CGSize, whole: CGSize? = nil, crease: CGRect? = nil) -> Fold {
        let w = size.width, h = size.height, whole = whole ?? size
        if let crease {
            if crease.height > crease.width { if crease.minX > 200, w - crease.maxX > 200 { return .book(left: crease.minX, gap: crease.width) } }
            else if crease.minY > 160, h - crease.maxY > 200 { return .laptop(top: crease.minY, gap: crease.height) }
        }
        if whole.height < 500 { return .turned }
        if w >= 800, w > h { return .spread(left: (w * 0.62).rounded()) }
        if w >= 600, h >= w { return .tower }
        return whole.width >= 420 && whole.width < 500 && whole.height < 750 ? .pocket : .phone   // no other iPhone is this short for its width, and a small iPad window keeps the picture
    }

    /// The row being said or heard at this moment, or the last one before it.
    static func row(_ starts: [Double], at time: Double) -> Int? { starts.lastIndex { $0 <= time + 0.05 } }
}
