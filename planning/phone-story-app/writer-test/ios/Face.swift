// The app's lettering, in one place. Two sets while Jeffrey compares them: today's, and narrow Helvetica (start the app with "narrow").
// Everything grows with the text size chosen in Settings.
import SwiftUI
import UIKit

enum Face {
    static let narrow = Trial.words.contains("narrow")
    private static let black = "HelveticaNeue-CondensedBlack", bold = "HelveticaNeue-CondensedBold"   // both come with every iPhone

    private static func points(_ style: Font.TextStyle) -> CGFloat {
        switch style { case .largeTitle: 34; case .title: 28; case .title2: 22; case .title3: 20; case .callout: 16; case .subheadline: 15; case .footnote: 13; case .caption: 12; case .caption2: 11; default: 17 }
    }
    /// Page titles and section headings.
    static func head(_ style: Font.TextStyle) -> Font {
        narrow ? .custom(black, size: points(style) * 1.2, relativeTo: style) : .system(style, design: .monospaced, weight: .black)
    }
    /// Buttons, labels and reading text. Narrow letters are kept for the short, strong ones; long text stays in regular Helvetica.
    static func text(_ style: Font.TextStyle, bold strong: Bool = false) -> Font {
        guard narrow else { return strong ? Font.system(style).bold() : .system(style) }
        return strong || style == .headline ? .custom(bold, size: points(style) * 1.14, relativeTo: style) : .custom("HelveticaNeue", size: points(style), relativeTo: style)
    }
    /// Minutes and seconds beside a slider.
    static var clock: Font { narrow ? .custom(bold, size: 16, relativeTo: .footnote) : .system(.footnote, design: .monospaced, weight: .bold) }
    /// The work log and the drawn stages, at a size the drawing works out itself.
    static func log(_ size: CGFloat, _ weight: Font.Weight) -> Font {
        narrow ? .custom(weight == .black || weight == .heavy ? black : bold, fixedSize: size * 1.15) : .system(size: size, weight: weight, design: .monospaced)
    }
}
func mono(_ size: CGFloat, _ weight: Font.Weight = .heavy) -> Font { Face.log(size, weight) }

/// Things side by side, or one under the other when the text is very large.
struct Row<Inside: View>: View {
    var spacing: CGFloat = 8
    @ViewBuilder let inside: Inside
    @Environment(\.dynamicTypeSize) private var type
    var body: some View { (type.isAccessibilitySize ? AnyLayout(VStackLayout(alignment: .leading, spacing: spacing)) : AnyLayout(HStackLayout(spacing: spacing))) { inside } }
}

extension View {
    /// The words of a page: a comfortable width for reading, in the middle of a big screen.
    func page(_ most: CGFloat = 760) -> some View { padding(.horizontal, 20).padding(.bottom, 40).frame(maxWidth: most).frame(maxWidth: .infinity) }
}

/// What the person is holding, for sentences about it.
@MainActor enum Device { static let name = UIDevice.current.userInterfaceIdiom == .pad || Trial.words.contains("pad") ? "iPad" : "iPhone" }
