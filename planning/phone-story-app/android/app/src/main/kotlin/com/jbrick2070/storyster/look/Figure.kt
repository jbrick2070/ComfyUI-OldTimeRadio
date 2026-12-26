// One paper person, worked out from the words that describe them. The writer says "old man, thin gray beard, worn house coat"; this picks the cuts.
// The same rules and shapes as writer-test/ios/Figure.swift.
@file:Suppress("NAME_SHADOWING", "EnumEntryName")
package com.jbrick2070.storyster.look

import android.graphics.Path
import com.jbrick2070.storyster.sound.Dice
import com.jbrick2070.storyster.story.CastMember

/** How somebody stands right now. open is the jaw, lift the hand, both 0 to 1. lit is 1 for whoever is speaking. */
class Pose(val open: Double = 0.0, val lift: Double = 0.0, val sway: Double = 0.0, val lit: Double = 1.0, val light: Tint = Tint.lamp)

class Figure(name: String, private val look: String, gender: String) {
    enum class Age { child, young, grown, old }
    enum class Body { person, machine, creature, thing }
    enum class Hair { short, slick, curly, long, bun, bob, wild, bald }
    enum class Hat { none, fedora, top, cap, helmet, veil, hood, scarf }
    enum class Wear { jacket, coat, dress, uniform, robe, apron }
    val body: Body
    val age: Age
    val woman: Boolean
    var hair: Hair
    var hat: Hat
    var wear: Wear
    val beard: Boolean
    val mustache: Boolean
    val glasses: Boolean
    val stooped: Boolean
    val girth: Double
    val height: Double
    val nose: Double
    var cloth: Tint      // clothes and hair, already dyed toward purple
    val crown: Tint

    init {
        val dice = Dice(name + look)
        fun has(any: String) = has(look, any)
        val parts = look.split(",").filter { it.isNotEmpty() }
        fun part(any: String) = parts.firstOrNull { has(it, any) } ?: ""
        body = when {
            has("woman|man|girl|boy|child|lady|gentleman|soldier|sailor|hair|beard") -> Body.person
            has("machine|robot|android|computer|engine|metallic|mechanical|console") || has(name, "machine|robot|computer|engine|gearbox|dispenser|reel|radio|ship|terminal|A.?I") -> Body.machine
            has("creature|animal|ghost|spirit|monster|beast|fur|feathers|wings|mist") -> Body.creature
            has(name, "the will|.s will|letter|note|book|diary|clock|door|house|box|map|painting|mirror") -> Body.thing
            else -> Body.person
        }
        woman = gender == "female" || gender != "male" && (has("woman|girl|lady") || !has("man|boy|gentleman") && dice.pick(2) == 0)
        age = if (has("child|girl|boy|little")) Age.child else if (has("old|elderly|aged|ancient|white-haired|wrinkled|gaunt")) Age.old else if (has("young|teenage|youth")) Age.young else Age.grown
        height = (if (age == Age.child) 0.72 else if (age == Age.old) 0.95 else if (woman) 0.96 else 1.02) + dice.pick(7) / 100.0 - 0.03
        girth = if (has("sturdy|stout|heavy|broad|large|big|plump|round|burly")) 1.22 else if (has("thin|slim|lean|gaunt|slender|frail")) 0.86 else 0.95 + dice.pick(12) / 100.0
        nose = 0.8 + dice.pick(5) / 10.0
        stooped = has("stooped|hunched|bent") || age == Age.old && dice.pick(3) == 0

        val locks = part("hair|haired")
        hair = when {
            has("bald") -> Hair.bald
            has(locks, "wild|matted|tousled|messy") -> Hair.wild
            has(locks, "curly|wavy|curls") -> Hair.curly
            has(locks, "slicked|slicked-back|neat") -> Hair.slick
            has(locks, "bun|tied|pinned") -> Hair.bun
            has(locks, "long") -> Hair.long
            has(locks, "shoulder|bob") -> Hair.bob
            has(locks, "short|cropped|thin|thinning") -> if (woman) Hair.bob else Hair.short
            woman -> listOf(Hair.long, Hair.bun, Hair.bob, Hair.curly)[dice.pick(4)]
            else -> listOf(Hair.short, Hair.slick, Hair.curly, Hair.short)[dice.pick(4)]
        }
        val shade = dye(locks) ?: if (has(locks, "blond|blonde|fair")) Tint(0xD8B25A) else if (age == Age.old) Tint(0xB9B2C6) else listOf(Tint(0x2C2140), Tint(0x5A3A2C), Tint(0x86603F))[dice.pick(3)]
        crown = shade.mix(Tint.plum, 0.42)

        hat = if (has("top hat|silk hat")) Hat.top else if (has("helmet")) Hat.helmet else if (has("veil")) Hat.veil else if (has("hood|hooded|shawl|shroud")) Hat.hood else if (has("scarf|headscarf") && woman) Hat.scarf else if (has("cap")) Hat.cap else if (has("hat|fedora")) Hat.fedora else Hat.none
        beard = !woman && has("beard|bearded"); mustache = !woman && has("mustache|moustache"); glasses = has("glasses|spectacles")
        val clothes = part("clothes|clothing|coat|jacket|dress|suit|uniform|shirt|robe|robes|cloak|gown|apron|rags|armor|shroud|sweater")
        wear = when {
            has("apron") -> Wear.apron
            has("uniform|armor") -> Wear.uniform
            has("robe|robes|cloak|gown|rags|shroud") -> Wear.robe
            has("dress") && !has("well-dressed|dressed") -> Wear.dress
            has("coat|overcoat") -> Wear.coat
            woman -> listOf(Wear.dress, Wear.jacket, Wear.coat)[dice.pick(3)]
            else -> listOf(Wear.jacket, Wear.coat, Wear.jacket)[dice.pick(3)]
        }
        cloth = (dye(clothes) ?: listOf(Tint(0x3D61B0), Tint(0x86603F), Tint(0x4C7A55), Tint(0xA83A45), Tint(0x8A8699))[dice.pick(5)]).mix(Tint.plum, 0.5)
    }

    /** Too close to tell apart at a glance: the outline has to differ, not only the color. */
    fun twin(other: Figure) = body == other.body && if (body == Body.person) woman == other.woman && age == other.age && hat == other.hat && hair == other.hair && beard == other.beard && mustache == other.mustache else cloth == other.cloth

    companion object {
        private val dyes = listOf("red|crimson|scarlet" to 0xA83A45, "green|olive" to 0x4C7A55, "blue|navy" to 0x3D61B0, "brown|tan|tweed|leather" to 0x86603F, "gray|grey|silver|steel" to 0x8A8699, "white|cream|beige|ivory" to 0xD6C6A8, "black|dark" to 0x4A3B63, "yellow|gold|golden" to 0xC2963E, "purple|violet" to 0x7A4BB5, "orange|copper" to 0xB96A38, "pink" to 0xB5668A)
        private fun dye(words: String) = dyes.firstOrNull { has(words, it.first) }?.let { Tint(it.second) }
        private fun has(words: String, any: String) = Regex("(?<!\bno )(?<!\bwithout )\b($any)\b", RegexOption.IGNORE_CASE).containsMatchIn(words)

        /** Everybody in a show, no two alike: a double is given other clothes, another hat or other hair until it can be told apart. */
        fun troupe(cast: List<CastMember>): Map<String, Figure> {
            val out = linkedMapOf<String, Figure>()
            val taken = mutableListOf<Figure>()
            val spare = listOf(0x3D61B0, 0xA83A45, 0x4C7A55, 0xC2963E, 0x8A8699, 0x86603F).map { Tint(it).mix(Tint.plum, 0.5) }
            for (one in cast) if (!one.look.isNullOrEmpty()) {
                val figure = Figure(one.name, one.look, one.gender)
                val bare = figure.hat == Hat.none && figure.age != Age.child
                var n = 0
                while (n < 16 && taken.any { it.twin(figure) }) {
                    figure.cloth = spare[(taken.size + n) % spare.size]
                    if (n > 0 || figure.body == Body.person) figure.hair = Hair.entries[(taken.size * 2 + n) % if (figure.woman) 7 else 4]
                    if (n > 3 && bare) figure.hat = if (n < 8) Hat.cap else if (n < 12) Hat.fedora else Hat.none   // out of hair, so a hat
                    if (n > 2) figure.wear = Wear.entries[(taken.size + n) % Wear.entries.size]
                    n++
                }
                taken += figure; out[one.name] = figure
            }
            return out
        }
    }

    // Feet at 0,0, facing right, about 460 tall. Mirror it to face left.
    fun draw(c: Paper, pose: Pose) {
        val dark = 1 - pose.lit; val rim = V(4, -3); val glow = 0.25 + 0.6 * pose.lit
        fun tone(t: Tint, down: Number = 0): Tint { return t.mix(Tint.ink, 0.18 + dark * 0.34 + down.toDouble()) }
        fun paper(path: Path, t: Tint, down: Number = 0) { val down = down.toDouble(); c.sheet(path, tone(t, down), rim = pose.light, from = rim, glow) }
        if (body != Body.person) return other(c, pose, ::paper, ::tone)
        val g = girth; val lean = if (stooped) 0.24 else 0.0
        c.save(); c.scale(height, height); c.rotate(pose.sway * 0.012)
        // legs or skirt
        val skirt = wear == Wear.dress || wear == Wear.robe || wear == Wear.apron && woman; val coat = wear == Wear.coat
        if (skirt) { paper(Cut.blob(listOf(p(-46 * g, -230), p(-70 * g, -110), p(-86 * g, -4), p(0, 4), p(80 * g, -4), p(62 * g, -110), p(40 * g, -230))), cloth, 0.1) }
        else {
            val leg = tone(cloth, 0.22)
            c.fill(Cut.poly(listOf(p(-40 * g, -200), p(-34, -4), p(-6, -4), p(2, -190))), leg); c.fill(Cut.poly(listOf(p(-6, -200), p(10, -4), p(40, -4), p(38 * g, -200))), leg)
            c.fill(Cut.blob(listOf(p(-40, -8), p(-38, 4), p(4, 4), p(-6, -10))), tone(Tint.ink)); c.fill(Cut.blob(listOf(p(8, -8), p(8, 4), p(56, 4), p(38, -11))), tone(Tint.ink))
        }
        c.at(0, -205, turn = lean) {
            val far = pose.lift * 0.3   // the arm behind
            c.at(20 * g, -122, turn = -0.35 - far) { c.fill(Cut.box(-13, -6, 26, 104, round = 13), tone(cloth, 0.26)) }
            // the body
            val hem = if (coat) 92.0 else 14.0; val wide = if (woman) 0.9 else 1.04
            paper(Cut.blob(listOf(p(-34 * g, -158), p(-58 * g * wide, -128), p(-52 * g, -60), p(-50 * g, hem * 0.5), p(-58 * g, hem), p(0, hem + 6), p(54 * g, hem), p(48 * g, hem * 0.5), p(50 * g, -56), p(50 * g * wide, -124), p(30 * g, -158), p(0, -166))), cloth)
            details(c, ::tone, g, hem)
            // the near arm, hinged at the shoulder and the elbow
            c.at(-24 * g, -124, turn = 0.12 - pose.lift * 0.95) {
                paper(Cut.box(-16, -10, 32, 94, round = 16), cloth, 0.08)
                c.at(0, 74, turn = -0.35 - pose.lift * 1.15) {
                    c.fill(Cut.blob(listOf(p(-9, 74), p(-11, 92), p(-2, 108), p(10, 104), p(12, 88), p(9, 74))), tone(Tint(0xC79A6B), 0.12))
                    paper(Cut.box(-14, -12, 28, 92, round = 13), cloth, 0.05)
                }
            }
            c.at(4, -152, scale = if (age == Age.child) 1.12 else 1.0, turn = -lean * 0.8) { head(c, pose, ::paper, ::tone) }
        }
        c.restore()
    }

    private fun details(c: Paper, tone: (Tint, Number) -> Tint, g: Number, hem: Number) { val g = g.toDouble(); val hem = hem.toDouble();
        val light = tone(cloth.mix(Tint.cream, 0.4), 0); val deep = tone(cloth, 0.3)
        when (wear) {
        Wear.jacket, Wear.coat -> { 
            c.fill(Cut.poly(listOf(p(8, -164), p(34 * g, -160), p(34 * g, -92))), light)
            c.fill(Cut.poly(listOf(p(-2, -166), p(22, -166), p(36 * g, -86), p(26, -80))), deep)
            if (wear == Wear.coat) { c.line(Cut.poly(listOf(p(34 * g, -84), p(36 * g, hem - 4))), deep, 3); for (y in ds(-56.0, -24, 8)) { c.fill(Cut.oval(26 * g, y, 4.5, 4.5), light) } }
        }
        Wear.uniform -> { 
            c.fill(Cut.box(-50 * g, -40, 98 * g, 13), deep); c.fill(Cut.box(20, -41, 17, 15, round = 3), tone(Tint.gold, 0))
            for (y in ds(-134.0, -108, -82, -58)) { c.fill(Cut.oval(28 * g, y, 4.5, 4.5), tone(Tint.gold, 0)) }
            c.fill(Cut.box(-52 * g, -152, 36, 12, round = 5), tone(Tint.gold, 0))
        }
        Wear.apron -> { c.fill(Cut.blob(listOf(p(8, -130), p(46 * g, -126), p(56 * g, -40), p(60 * g, 120), p(4, 124), p(6, -40))), light)
        }
        Wear.dress -> { c.fill(Cut.blob(listOf(p(4, -166), p(30, -162), p(26, -142), p(8, -150))), light); c.fill(Cut.box(-46 * g, -34, 92 * g, 10), deep)
        }
        Wear.robe -> { c.line(Cut.blob(listOf(p(20, -160), p(34 * g, -90), p(26, 0), p(34, 90)), closed = false), light, 5)
        }
        }
    }

    private fun head(c: Paper, pose: Pose, paper: (Path, Tint, Number) -> Unit, tone: (Tint, Number) -> Tint) {
        val skin = Tint(0x6A4A72); val old = age == Age.old; val n = nose * (if (woman) 0.78 else 1.0) * (if (age == Age.child) 0.55 else 1.0) * (if (old) 1.2 else 1.0); val chin = if (woman || age == Age.child) 0.86 else 1.0
        // hair and cloth that hang behind the neck
        if (hat != Hat.hood) {
            when (hair) {
            Hair.long -> { paper(Cut.blob(listOf(p(-24, -132), p(-58, -92), p(-62, -30), p(-56, 42), p(-28, 52), p(-6, 10), p(-4, -80))), crown, 0.05)
            }
            Hair.wild -> { paper(Cut.blob(listOf(p(-10, -146), p(-54, -138), p(-60, -104), p(-82, -84), p(-64, -58), p(-78, -24), p(-54, -14), p(-46, 24), p(-20, 8), p(-6, -60))), crown, 0.05)
            }
            Hair.bob -> { paper(Cut.blob(listOf(p(-20, -134), p(-56, -96), p(-58, -40), p(-40, -18), p(-8, -26), p(0, -90))), crown, 0.05)
            }
            Hair.bun -> { paper(Cut.oval(-54, -104, 23, 22), crown, 0.05)
            }
            else -> {
            }
            }
        }
        paper(Cut.blob(listOf(p(-26, -50), p(-24, -14), p(-34, 14), p(26, 14), p(18, -14), p(20, -42))), skin, 0.14)   // neck
        // the jaw swings from below the ear
        c.at(-4, -50, turn = pose.open * 0.30) {
            paper(Cut.blob(listOf(p(-14, -10), p(12, -4), p(43, 3), p(47, 8), p(41, 13), p(48 * chin, 24), p(38 * chin, 37), p(12, 34), p(-18, 18))), skin, 0)
            if (beard) { paper(Cut.blob(listOf(p(-20, -14), p(4, 4), p(34, 12), p(50, 20), p(54, 44), p(36, if (old) 82.0 else 62.0), p(6, 48), p(-20, 22))), crown, 0) }
        }
        paper(Cut.blob(listOf(p(-30, -44), p(-50, -72), p(-50, -104), p(-26, -134), p(8, -140), p(33, -126), p(41, -102), p(38, -91), p(43 + 5 * n, -77), p(44 + 13 * n, -67), p(42 + 11 * n, -60), p(42, -56), p(47, -51), p(40, -46), p(10, -44))), skin, 0)
        c.fill(Cut.blob(listOf(p(-12, -84), p(-18, -72), p(-10, -60), p(-2, -68), p(-3, -82))), tone(skin, 0.18))   // ear
        // the eye is a slit the light shines through
        c.fill(Cut.blob(listOf(p(20, -86), p(28, -92), p(36, -86), p(28, -83))), pose.light, 0.45 + 0.55 * pose.lit)
        c.line(Cut.blob(listOf(p(15, if (old) -99.0 else -101.0), p(27, -105), p(39, -102)), closed = false), tone(crown, 0.1), if (woman) 3.0 else if (old) 6.0 else 5.0)
        if (old) { c.line(Cut.blob(listOf(p(14, -76), p(24, -72), p(28, -62)), closed = false), tone(skin, 0.25), 2.5) }
        if (woman && age != Age.child) { c.fill(Cut.blob(listOf(p(38, -52), p(49, -53), p(47, -47), p(36, -47))), tone(Tint(0xB5445A), 0)) }
        if (mustache || beard) { paper(Cut.blob(listOf(p(22, -56), p(46, -60), p(56, -50), p(40, -45), p(18, -46))), crown, 0) }
        if (glasses) { c.line(Cut.oval(29, -87, 13, 11), pose.light, 3, 0.9); c.line(Cut.blob(listOf(p(16, -88), p(0, -86), p(-10, -82)), closed = false), pose.light, 2.5, 0.8) }
        if (hat != Hat.hood && hat != Hat.helmet) { // hair on top
            when (hair) {
            Hair.bald -> { if (old) { paper(Cut.blob(listOf(p(-30, -48), p(-54, -66), p(-54, -94), p(-38, -92), p(-26, -70))), crown, 0) }
            }
            Hair.slick -> { paper(Cut.blob(listOf(p(-32, -48), p(-55, -70), p(-56, -106), p(-30, -141), p(10, -147), p(38, -128), p(10, -124), p(-16, -104), p(-22, -74))), crown, 0)
            }
            Hair.curly, Hair.wild -> { 
                paper(Cut.join(listOf(p(30, -130), p(12, -143), p(-10, -147), p(-32, -139), p(-49, -122), p(-57, -100), p(-55, -78), p(-42, -62), p(-20, -120), p(4, -124), p(-34, -96)).map { Cut.oval(it.x, it.y, 18, 17) }), crown, 0)
            }
            else -> { paper(Cut.blob(listOf(p(-28, -52), p(-54, -74), p(-55, -106), p(-32, -138), p(6, -147), p(35, -132), p(42, -106), p(26, -118), p(0, -114), p(-14, -96), p(-18, -70))), crown, 0)
            }
            }
        }
        val felt = cloth.mix(Tint.ink, 0.35)
        when (hat) {
        Hat.none -> {
        }
        Hat.fedora -> { paper(Cut.blob(listOf(p(-52, -118), p(-46, -166), p(-20, -180), p(4, -170), p(26, -174), p(38, -122))), felt, 0); c.fill(Cut.poly(listOf(p(-51, -134), p(36, -138), p(38, -122), p(-52, -118))), tone(cloth.mix(Tint.gold, 0.4), 0)); paper(Cut.blob(listOf(p(-78, -112), p(-50, -124), p(36, -128), p(76, -108), p(40, -112), p(-40, -108))), felt, 0)
        }
        Hat.top -> { paper(Cut.poly(listOf(p(-48, -120), p(-54, -222), p(40, -224), p(34, -124))), Tint(0x2C2140), 0); c.fill(Cut.poly(listOf(p(-49, -138), p(35, -142), p(34, -124), p(-48, -120))), tone(Tint.gold, 0.1)); paper(Cut.blob(listOf(p(-74, -114), p(-46, -122), p(34, -126), p(66, -114), p(30, -112), p(-40, -108))), Tint(0x2C2140), 0)
        }
        Hat.cap -> { paper(Cut.blob(listOf(p(-56, -106), p(-54, -138), p(-24, -158), p(14, -156), p(38, -134), p(74, -118), p(66, -110), p(34, -114), p(-20, -110))), felt, 0)
        }
        Hat.helmet -> { paper(Cut.blob(listOf(p(-56, -62), p(-62, -112), p(-32, -154), p(12, -156), p(44, -124), p(46, -102), p(4, -102), p(-6, -56))), Tint(0x8A8699).mix(Tint.plum, 0.4), 0)
        }
        Hat.veil -> { c.fill(Cut.blob(listOf(p(-46, -140), p(10, -156), p(46, -134), p(66, -70), p(60, -20), p(10, -24), p(-60, 30), p(-72, -60))), tone(Tint.ink, 0), 0.26); paper(Cut.blob(listOf(p(-52, -118), p(-34, -152), p(14, -156), p(42, -126), p(-10, -132))), felt, 0)
        }
        Hat.hood -> { paper(Cut.blob(listOf(p(30, -150), p(-20, -162), p(-62, -122), p(-70, -50), p(-58, 24), p(10, 30), p(-8, -14), p(-18, -70), p(-2, -118), p(40, -128))), cloth, 0.06)
        }
        Hat.scarf -> { paper(Cut.blob(listOf(p(34, -138), p(-12, -152), p(-56, -118), p(-62, -52), p(-30, -10), p(28, -6), p(2, -26), p(-14, -70), p(0, -116), p(38, -118))), cloth.mix(Tint.cream, 0.2), 0)
        }
        }
    }

    // What is not a person: a machine with a lit grille for a mouth, a soft creature, or a thing that glows when it speaks.
    private fun other(c: Paper, pose: Pose, paper: (Path, Tint, Number) -> Unit, tone: (Tint, Number) -> Tint) {
        val shine = 0.25 + 0.75 * pose.open
        when (body) {
        Body.machine -> { 
            paper(Cut.box(-86, -210, 172, 206, round = 16), cloth, 0.1); paper(Cut.box(-66, -372, 132, 150, round = 22), cloth, 0); c.fill(Cut.box(-20, -228, 40, 24), tone(cloth, 0.3))
            c.line(Cut.poly(listOf(p(0, -372), p(0, -410))), tone(cloth, 0), 6); c.fill(Cut.oval(0, -416, 11, 11), pose.light, 0.4 + 0.6 * pose.lit)
            for (x in ds(-28.0, 32)) { c.fill(Cut.oval(x, -326, 15, 15), pose.light, 0.45 + 0.55 * pose.lit) }
            for (i in 0 until 6) { val h = 6 + 24 * pose.open * (if (i % 2 == 0) 1.0 else 0.6); c.fill(Cut.box(-40 + (i).toDouble() * 14, -268 - h / 2, 8, h, round = 3), pose.light, shine) }
            for (i in 0 until 3) { c.fill(Cut.oval(-46 + (i).toDouble() * 46, -156, 15, 15), tone(cloth, 0.35)); c.at(-46 + (i).toDouble() * 46, -156, turn = pose.sway + (i).toDouble()) { c.line(Cut.poly(listOf(p(0, 0), p(0, -11))), pose.light, 3, 0.8) } }
            c.fill(Cut.box(-60, -110, 120, 12, round = 4), tone(cloth, 0.35)); c.fill(Cut.box(-60, -84, 120, 12, round = 4), tone(cloth, 0.35))
        }
        Body.creature -> { 
            paper(Cut.blob(listOf(p(-20, -380), p(-86, -300), p(-84, -150), p(-110, -10), p(-62, -34), p(-30, 0), p(0, -34), p(34, 0), p(62, -34), p(104, -6), p(80, -150), p(76, -300), p(24, -382))), cloth, 0)
            for (x in ds(-8.0, 40)) { c.fill(Cut.oval(x, -290, 12, 17), pose.light, 0.5 + 0.5 * pose.lit) }
            c.fill(Cut.oval(18, -236, 15 + 6 * pose.open, 4 + 24 * pose.open), pose.light, shine)
        }
        else -> { 
            c.glow(p(0, -210), 230, pose.light, 0.5 * shine)
            paper(Cut.box(-90, -310, 180, 220, round = 6), Tint.cream.mix(cloth, 0.35), 0)
            for (i in 0 until 6) { c.fill(Cut.box(-64, -274 + (i).toDouble() * 27, ds(128.0, 110, 122, 90, 118, 60)[i], 7, round = 3), tone(cloth, 0.25)) }
            paper(Cut.poly(listOf(p(-120, -90), p(120, -90), p(96, -70), p(-96, -70))), cloth, 0.2); paper(Cut.box(-20, -70, 40, 70), cloth, 0.25)
        }
        }
    }

}
