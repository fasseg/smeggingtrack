//! Guitar/bass tuning presets for transcription (MIDI, highest string first).

/// One preset: guitar strings and the matching 4-string bass.
struct Preset {
    key: &'static str,
    name: &'static str,
    guitar: [u8; 6],
    bass: [u8; 4],
}

const PRESETS: [Preset; 15] = [
    Preset { key: "e-standard", name: "E standard", guitar: [64, 59, 55, 50, 45, 40], bass: [43, 38, 33, 28] },
    Preset { key: "drop-d", name: "Drop D", guitar: [64, 59, 55, 50, 45, 38], bass: [43, 38, 33, 26] },
    Preset { key: "eb-standard", name: "E♭ standard", guitar: [63, 58, 54, 49, 44, 39], bass: [42, 37, 32, 27] },
    Preset { key: "drop-c#", name: "Drop C♯", guitar: [63, 58, 54, 49, 44, 37], bass: [42, 37, 32, 25] },
    Preset { key: "d-standard", name: "D standard", guitar: [62, 57, 53, 48, 43, 38], bass: [41, 36, 31, 26] },
    Preset { key: "drop-c", name: "Drop C", guitar: [62, 57, 53, 48, 43, 36], bass: [41, 36, 31, 24] },
    Preset { key: "c#-standard", name: "C♯ standard", guitar: [61, 56, 52, 47, 42, 37], bass: [40, 35, 30, 25] },
    Preset { key: "drop-b", name: "Drop B", guitar: [61, 56, 52, 47, 42, 35], bass: [40, 35, 30, 23] },
    Preset { key: "c-standard", name: "C standard", guitar: [60, 55, 51, 46, 41, 36], bass: [39, 34, 29, 24] },
    Preset { key: "drop-a#", name: "Drop A♯", guitar: [60, 55, 51, 46, 41, 34], bass: [39, 34, 29, 22] },
    Preset { key: "b-standard", name: "B standard", guitar: [59, 54, 50, 45, 40, 35], bass: [38, 33, 28, 23] },
    Preset { key: "drop-a", name: "Drop A", guitar: [59, 54, 50, 45, 40, 33], bass: [38, 33, 28, 21] },
    Preset { key: "dadgad", name: "DADGAD", guitar: [62, 57, 55, 50, 45, 38], bass: [43, 38, 33, 26] },
    Preset { key: "open-g", name: "Open G", guitar: [62, 59, 55, 50, 43, 38], bass: [43, 38, 33, 28] },
    Preset { key: "open-d", name: "Open D", guitar: [62, 57, 54, 50, 45, 38], bass: [43, 38, 33, 26] },
];

const NOTE_NAMES: [&str; 12] = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "G♯", "A", "B♭", "B"];

/// Tuning choice for a song; `Auto` picks E standard, drop D or 5-string bass from the notes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Tuning {
    #[default]
    Auto,
    Preset(usize),
}

impl Tuning {
    pub fn all() -> impl Iterator<Item = Tuning> {
        std::iter::once(Tuning::Auto).chain((0..PRESETS.len()).map(Tuning::Preset))
    }

    fn preset(self) -> Option<&'static Preset> {
        match self {
            Tuning::Auto => None,
            Tuning::Preset(i) => PRESETS.get(i),
        }
    }

    pub fn name(self) -> &'static str {
        self.preset().map_or("Auto", |p| p.name)
    }

    /// Name plus strings low to high, e.g. "C standard (C F B♭ E♭ G C)".
    pub fn label(self) -> String {
        match self.preset() {
            None => "Auto (E standard / drop D)".into(),
            Some(p) => {
                let notes: Vec<&str> = p.guitar.iter().rev().map(|m| NOTE_NAMES[usize::from(*m) % 12]).collect();
                format!("{} ({})", p.name, notes.join(" "))
            }
        }
    }

    pub fn key(self) -> &'static str {
        self.preset().map_or("auto", |p| p.key)
    }

    pub fn from_key(key: &str) -> Option<Tuning> {
        let key: String = key.trim().to_ascii_lowercase();
        if key == "auto" {
            return Some(Tuning::Auto);
        }
        PRESETS.iter().position(|p| p.key == key).map(Tuning::Preset)
    }

    pub fn guitar(self) -> Option<Vec<u8>> {
        self.preset().map(|p| p.guitar.to_vec())
    }

    pub fn bass(self) -> Option<Vec<u8>> {
        self.preset().map(|p| p.bass.to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_roundtrip_and_c_standard() {
        for t in Tuning::all() {
            assert_eq!(Tuning::from_key(t.key()), Some(t));
        }
        let c: Tuning = Tuning::from_key("C-Standard").unwrap();
        assert_eq!(c.label(), "C standard (C F B♭ E♭ G C)");
        assert_eq!(c.bass(), Some(vec![39, 34, 29, 24]));
        // Every standard/drop preset is E standard shifted; basses match the guitar's low strings.
        for p in &PRESETS[..12] {
            assert_eq!(p.bass[1..], p.guitar[3..].iter().map(|m| m - 12).collect::<Vec<u8>>()[..]);
        }
    }
}
