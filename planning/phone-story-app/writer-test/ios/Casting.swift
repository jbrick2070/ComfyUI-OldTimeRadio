// Who plays whom. One place settles whether a character is a woman or a man, and one place hands out the voices,
// so the voices, the pictures and the saved show can never disagree.
import Foundation

/// One of Kokoro's 28 English voices, by its number in voices.bin.
struct KokoroVoice: Hashable, Sendable {
    let id: Int32
    var british: Bool { id >= 20 }
    var name: String { Self.names[Int(id)] }
    private static let names = ["Alloy", "Aoede", "Bella", "Heart", "Jessica", "Kore", "Nicole", "Nova", "River", "Sarah", "Sky",
                                "Adam", "Echo", "Eric", "Fenrir", "Liam", "Michael", "Onyx", "Puck", "Santa",
                                "Alice", "Emma", "Isabella", "Lily", "Daniel", "Fable", "George", "Lewis"]
    static let heart = Self(id: 3), fenrir = Self(id: 14), michael = Self(id: 16), george = Self(id: 26)

    /// A different voice for each character, by gender. George is kept for the announcer.
    static func cast(_ members: [CastMember]) -> [String: KokoroVoice] {
        let women: [Int32] = [3, 21, 2, 9, 22, 5, 1, 7, 20, 4, 23, 0, 8, 10, 6], men: [Int32] = [14, 16, 24, 18, 27, 11, 15, 13, 12, 17, 25, 19]   // the best first
        let either: [Int32] = [17, 8, 25, 0] + zip(women.reversed(), men.reversed()).flatMap { [$0, $1] }
        var out: [String: KokoroVoice] = [Script.announcer: .george], used: [Int32: Int] = [:]
        for member in members where out[member.name] == nil {
            let pool = member.gender == "female" ? women : member.gender == "male" ? men : either
            let least = pool.map { used[$0, default: 0] }.min()!, id = pool.first { used[$0, default: 0] == least }!   // only a very big cast shares
            used[id, default: 0] += 1
            out[member.name] = Self(id: id)
        }
        return out
    }
}

enum Casting {
    private static let women: Set<String> = ["female", "woman", "girl", "she", "her", "lady"], men: Set<String> = ["male", "man", "boy", "he", "him", "gentleman"]
    private static let machines: Set<String> = ["robot", "android", "machine", "computer", "probe", "spacecraft", "drone", "rover", "object", "device"]
    private static let womanly: Set<String> = ["mother", "wife", "daughter", "sister", "aunt", "niece", "grandmother", "widow", "waitress", "actress", "queen", "princess", "duchess", "countess", "landlady", "heiress", "hostess", "mrs", "miss", "ms", "madame", "lady", "witch", "nun"]
    private static let manly: Set<String> = ["father", "husband", "son", "brother", "uncle", "nephew", "grandfather", "widower", "waiter", "actor", "king", "prince", "duke", "count", "landlord", "mr", "sir", "lord", "monk", "fisherman"]
    // Names nearly always given to one or the other. One that goes either way, such as Robin or Sam, is left out on purpose.
    private static let herNames = names("Abigail Ada Adele Agatha Agnes Alice Alma Amanda Amelia Amy Ana Andrea Angela Anita Ann Anna Anne Annie Audrey Ava Barbara Beatrice Bella Bertha Bess Beth Betty Bonnie Bridget Carla Carmen Carol Caroline Catherine Cecilia Charlotte Chloe Christine Clara Claire Clementine Cora Cordelia Daisy Daphne Deborah Delia Della Diana Dolores Dora Doris Dorothy Dot Edith Edna Eileen Elaine Eleanor Elena Eliza Elizabeth Ella Ellen Elsa Elsie Emily Emma Esther Ethel Eva Eve Evelyn Fiona Flora Florence Frances Gertrude Gloria Grace Greta Hannah Harriet Hazel Heather Helen Helena Henrietta Hilda Holly Ida Ines Irene Iris Isabel Isabella Ivy Jane Janet Jean Jennifer Jenny Jessica Joan Josephine Joyce Judith Julia Juliet June Karen Kate Katherine Kathleen Katie Laura Lena Leila Lila Lillian Lily Linda Lisa Lois Lola Lorraine Louise Lucia Lucille Lucy Lydia Mabel Madeline Maeve Maggie Mara Marcia Margaret Margot Maria Marian Marie Marina Marjorie Marla Marlene Marta Martha Mary Matilda Maud Mavis Maya Mei Mildred Millie Mina Minnie Mira Miriam Molly Mona Monica Myra Myrtle Nadia Nancy Naomi Natalie Nell Nellie Nina Nora Norma Olga Olive Olivia Opal Ophelia Patricia Paula Pauline Pearl Peggy Penelope Penny Phoebe Phyllis Polly Priya Rachel Rebecca Rhoda Rita Roberta Rosa Rosalind Rose Rosemary Rosie Ruby Ruth Sadie Sally Sandra Sarah Sara Selma Sheila Shirley Silvia Sofia Sonia Sophia Sophie Stella Susan Suzanne Sylvia Tess Thelma Theresa Trudy Ursula Vera Veronica Victoria Viola Violet Virginia Vivian Wanda Wilma Winifred Yvonne Zelda Zoe Aisha Amara Aria Astrid Beatrix Camila Celeste Celia Chiara Dahlia Eloise Elara Fatima Freya Gwen Hattie Imogen Ingrid Isla Keiko Layla Leah Leona Lyra Maisie Maren Mila Nadine Nia Noor Odette Petra Rosalie Rowena Simone Thea Tilda Yara Yuki Zara")
    private static let hisNames = names("Aaron Abe Abraham Adam Albert Alfred Amos Andrew Anthony Archie Arnold Arthur Ben Benjamin Benny Bernard Bert Bill Billy Bob Boris Brian Bruce Bruno Calvin Carl Carlos Cecil Charles Charlie Chester Clarence Clark Claude Clifford Clyde Cyrus Daniel Dave David Dennis Desmond Dex Diego Donald Douglas Duncan Earl Ed Eddie Edgar Edmund Edward Edwin Eli Elias Elmer Emil Eric Ernest Ethan Eugene Felix Finn Floyd Francisco Frank Franklin Fred Frederick Gary Geoffrey George Gerald Gilbert Giles Gordon Graham Greg Gus Gustav Harold Harry Harvey Hector Henry Herbert Herman Homer Horace Howard Hugh Hugo Ian Igor Ira Isaac Ivan Jack Jacob Jake James Jasper Jeff Jeffrey Jerome Jerry Jim Jimmy Joe Joel John Johnny Jonah Jonathan Jorge Jose Joseph Josh Joshua Juan Karl Keith Kenneth Kevin Larry Lawrence Leo Leon Leonard Leroy Lester Lewis Liam Lionel Louis Lucas Luis Luke Luther Malcolm Marco Marcus Mario Mark Martin Marvin Matthew Maurice Max Michael Miguel Mike Miles Milton Mitch Morris Mort Moses Nathan Ned Neil Nicholas Nick Nigel Norman Oliver Omar Oscar Otis Otto Owen Pablo Patrick Paul Pedro Percy Peter Phil Philip Phillip Rafael Ralph Ray Raymond Reginald Rex Richard Rick Robert Roderick Roger Roland Ron Ronald Roy Rufus Rupert Russell Samuel Saul Scott Sean Sebastian Seth Sherman Sidney Silas Simon Stanley Stephen Steve Steven Stuart Ted Theodore Thomas Tim Timothy Tobias Tom Tommy Tony Tyler Vernon Victor Vincent Virgil Vladimir Wallace Walt Walter Warren Wilbur Will William Winston Zachary Ahmed Ali Amir Angus Atticus August Barnaby Bartholomew Caleb Callum Conrad Cornelius Dale Dante Declan Dominic Elijah Enzo Ephraim Everett Ezra Fergus Gabriel Gideon Harlan Hassan Hiro Ibrahim Isaiah Jax Jed Jedediah Jonas Kenji Kwame Levi Magnus Mateo Mohammed Nathaniel Nico Noah Nolan Orson Quentin Raj Ravi Reuben Roman Santiago Solomon Sven Tariq Theo Wyatt")
    private static func names(_ list: String) -> Set<String> { Set(list.lowercased().split(separator: " ").map(String.init)) }
    private static func words(_ text: String) -> [String] { text.lowercased().replacingOccurrences(of: "’", with: "'").split { !$0.isLetter && $0 != "'" }.map(String.init) }   // "a man's hat" is no man

    /// "female", "male", or "" for a machine, a ghost, or anyone nothing is known about.
    /// `said` is what the writer put in the male-or-female slot; `card` is who they are, where only the first few words are sure to be about them.
    static func gender(name: String, said: String = "", card: String = "") -> String {
        func which(_ word: String, _ hers: Set<String>, _ his: Set<String>) -> String? { hers.contains(word) ? "female" : his.contains(word) ? "male" : nil }
        let told = Set(words(said).compactMap { which($0, women, men) })
        if told.count == 1 { return told.first! }   // "male or female" says nothing
        if unseen(said) || words(said).last.map(machines.contains) == true { return "" }   // a probe called Lucy is no woman; a computer programmer may be
        let called = words(name)
        if let title = called.first.flatMap({ which($0, womanly, manly) }) { return title }
        if called.first != "the", let known = called.lazy.compactMap({ which($0, herNames, hisNames) }).first { return known }
        if let title = called.lazy.compactMap({ which($0, womanly, manly) }).first { return title }
        // "a retired waitress" is about them; whoever comes after "mourns his" or "searches for" is somebody else.
        let own = words(card).prefix(5).prefix { !["her", "his", "their", "my", "whose", "for", "of", "to", "with", "who", "that", "and", "wants"].contains($0) }
        for (i, word) in own.enumerated() {
            if let grown = which(word, ["woman", "girl"], ["man", "boy"]), i == 0 || own[i - 1] != "the" { return grown }   // "hunts the man who did it"
            if let role = which(word, womanly, manly) { return role }
        }
        return ""
    }

    /// Whether the writer meant a voice nobody can see.
    static func unseen(_ said: String) -> Bool {   // "female, soft voice" is somebody
        let slot = Set(words(said))
        return !slot.isDisjoint(with: ["unseen", "genderless", "bodiless", "disembodied"]) || !slot.isDisjoint(with: ["voice", "force"]) && slot.isDisjoint(with: women.union(men))
    }
}
