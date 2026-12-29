// Who plays whom. One place settles whether a character is a woman or a man, and one place hands out the voices,
// so the voices, the pictures and the saved show can never disagree. The lists come from writer-test/ios/Casting.swift.
package com.jbrick2070.storyster.story

/** One of Kokoro's 28 English voices, by its number in voices.bin. */
@JvmInline value class KokoroVoice(val id: Int) {
    val british get() = id >= 20
    val name get() = NAMES[id]

    companion object {
        private val NAMES = listOf("Alloy", "Aoede", "Bella", "Heart", "Jessica", "Kore", "Nicole", "Nova", "River", "Sarah", "Sky",
            "Adam", "Echo", "Eric", "Fenrir", "Liam", "Michael", "Onyx", "Puck", "Santa",
            "Alice", "Emma", "Isabella", "Lily", "Daniel", "Fable", "George", "Lewis")
        val GEORGE = KokoroVoice(26)
        val count get() = NAMES.size
        // the best first
        private val women = listOf(3, 21, 2, 9, 22, 5, 1, 7, 20, 4, 23, 0, 8, 10, 6)
        private val men = listOf(14, 16, 24, 18, 27, 11, 15, 13, 12, 17, 25, 19)
        private val either = listOf(17, 8, 25, 0) + women.reversed().zip(men.reversed()).flatMap { listOf(it.first, it.second) }

        /** A different voice for each character, by gender. George is kept for the announcer. */
        fun cast(members: List<CastMember>): Map<String, KokoroVoice> {
            val out = linkedMapOf(Script.ANNOUNCER to GEORGE)
            val used = mutableMapOf<Int, Int>()
            for (member in members) if (member.name !in out) {
                val pool = when (member.gender) { "female" -> women; "male" -> men; else -> either }
                val id = pool.minBy { used[it] ?: 0 }   // only a very big cast shares
                used[id] = (used[id] ?: 0) + 1
                out[member.name] = KokoroVoice(id)
            }
            return out
        }
    }
}

object Casting {
    private val women = setOf("female", "woman", "girl", "she", "her", "lady")
    private val men = setOf("male", "man", "boy", "he", "him", "gentleman")
    private val machines = setOf("robot", "android", "machine", "computer", "probe", "spacecraft", "drone", "rover", "object", "device")
    private val womanly = setOf("mother", "wife", "daughter", "sister", "aunt", "niece", "grandmother", "widow", "waitress", "actress", "queen", "princess", "duchess", "countess", "landlady", "heiress", "hostess", "mrs", "miss", "ms", "madame", "lady", "witch", "nun")
    private val manly = setOf("father", "husband", "son", "brother", "uncle", "nephew", "grandfather", "widower", "waiter", "actor", "king", "prince", "duke", "count", "landlord", "mr", "sir", "lord", "monk", "fisherman")
    // Names nearly always given to one or the other. One that goes either way, such as Robin or Sam, is left out on purpose.
    private val herNames = names("""
        Abigail Ada Adele Agatha Agnes Alice Alma Amanda Amelia Amy Ana Andrea Angela Anita Ann Anna Anne Annie Audrey Ava Barbara Beatrice Bella Bertha Bess
        Beth Betty Bonnie Bridget Carla Carmen Carol Caroline Catherine Cecilia Charlotte Chloe Christine Clara Claire Clementine Cora Cordelia Daisy Daphne
        Deborah Delia Della Diana Dolores Dora Doris Dorothy Dot Edith Edna Eileen Elaine Eleanor Elena Eliza Elizabeth Ella Ellen Elsa Elsie Emily Emma
        Esther Ethel Eva Eve Evelyn Fiona Flora Florence Frances Gertrude Gloria Grace Greta Hannah Harriet Hazel Heather Helen Helena Henrietta Hilda Holly
        Ida Ines Irene Iris Isabel Isabella Ivy Jane Janet Jean Jennifer Jenny Jessica Joan Josephine Joyce Judith Julia Juliet June Karen Kate Katherine
        Kathleen Katie Laura Lena Leila Lila Lillian Lily Linda Lisa Lois Lola Lorraine Louise Lucia Lucille Lucy Lydia Mabel Madeline Maeve Maggie Mara
        Marcia Margaret Margot Maria Marian Marie Marina Marjorie Marla Marlene Marta Martha Mary Matilda Maud Mavis Maya Mei Mildred Millie Mina Minnie Mira
        Miriam Molly Mona Monica Myra Myrtle Nadia Nancy Naomi Natalie Nell Nellie Nina Nora Norma Olga Olive Olivia Opal Ophelia Patricia Paula Pauline Pearl
        Peggy Penelope Penny Phoebe Phyllis Polly Priya Rachel Rebecca Rhoda Rita Roberta Rosa Rosalind Rose Rosemary Rosie Ruby Ruth Sadie Sally Sandra Sarah
        Sara Selma Sheila Shirley Silvia Sofia Sonia Sophia Sophie Stella Susan Suzanne Sylvia Tess Thelma Theresa Trudy Ursula Vera Veronica Victoria Viola
        Violet Virginia Vivian Wanda Wilma Winifred Yvonne Zelda Zoe Aisha Amara Aria Astrid Beatrix Camila Celeste Celia Chiara Dahlia Eloise Elara Fatima
        Freya Gwen Hattie Imogen Ingrid Isla Keiko Layla Leah Leona Lyra Maisie Maren Mila Nadine Nia Noor Odette Petra Rosalie Rowena Simone Thea Tilda Yara
        Yuki Zara""")
    private val hisNames = names("""
        Aaron Abe Abraham Adam Albert Alfred Amos Andrew Anthony Archie Arnold Arthur Ben Benjamin Benny Bernard Bert Bill Billy Bob Boris Brian Bruce Bruno
        Calvin Carl Carlos Cecil Charles Charlie Chester Clarence Clark Claude Clifford Clyde Cyrus Daniel Dave David Dennis Desmond Dex Diego Donald Douglas
        Duncan Earl Ed Eddie Edgar Edmund Edward Edwin Eli Elias Elmer Emil Eric Ernest Ethan Eugene Felix Finn Floyd Francisco Frank Franklin Fred Frederick
        Gary Geoffrey George Gerald Gilbert Giles Gordon Graham Greg Gus Gustav Harold Harry Harvey Hector Henry Herbert Herman Homer Horace Howard Hugh Hugo
        Ian Igor Ira Isaac Ivan Jack Jacob Jake James Jasper Jeff Jeffrey Jerome Jerry Jim Jimmy Joe Joel John Johnny Jonah Jonathan Jorge Jose Joseph Josh
        Joshua Juan Karl Keith Kenneth Kevin Larry Lawrence Leo Leon Leonard Leroy Lester Lewis Liam Lionel Louis Lucas Luis Luke Luther Malcolm Marco Marcus
        Mario Mark Martin Marvin Matthew Maurice Max Michael Miguel Mike Miles Milton Mitch Morris Mort Moses Nathan Ned Neil Nicholas Nick Nigel Norman
        Oliver Omar Oscar Otis Otto Owen Pablo Patrick Paul Pedro Percy Peter Phil Philip Phillip Rafael Ralph Ray Raymond Reginald Rex Richard Rick Robert
        Roderick Roger Roland Ron Ronald Roy Rufus Rupert Russell Samuel Saul Scott Sean Sebastian Seth Sherman Sidney Silas Simon Stanley Stephen Steve
        Steven Stuart Ted Theodore Thomas Tim Timothy Tobias Tom Tommy Tony Tyler Vernon Victor Vincent Virgil Vladimir Wallace Walt Walter Warren Wilbur Will
        William Winston Zachary Ahmed Ali Amir Angus Atticus August Barnaby Bartholomew Caleb Callum Conrad Cornelius Dale Dante Declan Dominic Elijah Enzo
        Ephraim Everett Ezra Fergus Gabriel Gideon Harlan Hassan Hiro Ibrahim Isaiah Jax Jed Jedediah Jonas Kenji Kwame Levi Magnus Mateo Mohammed Nathaniel
        Nico Noah Nolan Orson Quentin Raj Ravi Reuben Roman Santiago Solomon Sven Tariq Theo Wyatt""")

    private fun names(list: String) = list.lowercase().split(Regex("\\s+")).filter { it.isNotEmpty() }.toSet()
    private fun words(text: String) = text.lowercase().replace("’", "'").cut { !it.isLetter() && it != '\'' }   // "a man's hat" is no man
    fun isFirstName(name: String) = name.lowercase().let { it in herNames || it in hisNames }
    private fun which(word: String, hers: Set<String>, his: Set<String>) = if (word in hers) "female" else if (word in his) "male" else null

    /** "female", "male", or "" for a machine, a ghost, or anyone nothing is known about. */
    fun gender(name: String, said: String = "", card: String = ""): String {
        val told = words(said).mapNotNull { which(it, women, men) }.toSet()
        if (told.size == 1) return told.first()   // "male or female" says nothing
        if (unseen(said) || words(said).lastOrNull() in machines) return ""   // a probe called Lucy is no woman
        val called = words(name)
        called.firstOrNull()?.let { which(it, womanly, manly) }?.let { return it }
        if (called.firstOrNull() != "the") called.firstNotNullOfOrNull { which(it, herNames, hisNames) }?.let { return it }
        called.firstNotNullOfOrNull { which(it, womanly, manly) }?.let { return it }
        // "a retired waitress" is about them; whoever comes after "mourns his" is somebody else.
        val stop = setOf("her", "his", "their", "my", "whose", "for", "of", "to", "with", "who", "that", "and", "wants")
        val own = words(card).take(5).takeWhile { it !in stop }
        for ((i, word) in own.withIndex()) {
            which(word, setOf("woman", "girl"), setOf("man", "boy"))?.let { if (i == 0 || own[i - 1] != "the") return it }
            which(word, womanly, manly)?.let { return it }
        }
        return ""
    }

    /** Whether the writer meant a voice nobody can see. */
    fun unseen(said: String): Boolean {
        val slot = words(said).toSet()
        return slot.any { it in setOf("unseen", "genderless", "bodiless", "disembodied") } || (("voice" in slot || "force" in slot) && slot.none { it in women || it in men })
    }
}

/** Pieces between the characters `at` picks, with no empty ones. */
inline fun String.cut(at: (Char) -> Boolean): List<String> {
    val out = mutableListOf<String>()
    var from = 0
    for (i in 0..length) if (i == length || at(this[i])) { if (i > from) out += substring(from, i); from = i + 1 }
    return out
}
