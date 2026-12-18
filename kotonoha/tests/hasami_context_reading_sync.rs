//! hasami が隣の語との並びで選び直した読みと、合成した語を、HSD読込から音声処理まで検証する。
//!
//! 対象は、機能語との並びで決まる読み（何の・こんな風に・二人の間・後に）、成句の読み、
//! 複合語の後ろの要素の連濁、伏せ字、位取りの漢数字。同じ字で元の読みが正しい並びも対にする。

use hasami::dict::{DictBuilder, DictEntry};
use kotonoha::njd::InputToken;
use kotonoha::{Engine, mora, phoneme};

struct Fixture {
    engine: Engine,
    analyzer: hasami::Analyzer,
    // Windowsでも辞書のmmapを閉じてから一時ファイルを消す。
    _directory: tempfile::TempDir,
}

const NOUN: &str = "名詞,一般,*,*";
const NUMBER: &str = "名詞,数,*,*";
const COUNTER: &str = "名詞,接尾,助数詞,*";
const VERB: &str = "動詞,自立,*,*";

/// (表層形, 品詞, 読み, 発音, コスト)。同じ表層の候補は、コストの低い方が先に選ばれる。
const WORDS: &[(&str, &str, &str, &str, i16)] = &[
    ("の", "助詞,連体化,*,*", "ノ", "ノ", 0),
    ("が", "助詞,格助詞,一般,*", "ガ", "ガ", 0),
    ("を", "助詞,格助詞,一般,*", "ヲ", "ヲ", 0),
    ("に", "助詞,格助詞,一般,*", "ニ", "ニ", 0),
    ("何", "名詞,代名詞,一般,*", "ナニ", "ナニ", 0),
    ("何", "名詞,代名詞,一般,*", "ナン", "ナン", 5000),
    ("話", NOUN, "ハナシ", "ハナシ", 0),
    ("百", NUMBER, "ヒャク", "ヒャク", 0),
    ("人", COUNTER, "ニン", "ニン", 0),
    ("風", NOUN, "カゼ", "カゼ", 0),
    ("風", "名詞,接尾,一般,*", "フウ", "フー", 5000),
    ("こんな", "連体詞,*,*,*", "コンナ", "コンナ", 0),
    ("間", NOUN, "マ", "マ", 0),
    ("間", "名詞,副詞可能,*,*", "アイダ", "アイダ", 5000),
    ("二人", NOUN, "フタリ", "フタリ", -10),
    ("後", "名詞,副詞可能,*,*", "アト", "アト", 0),
    ("後に", "副詞,一般,*,*", "ノチニ", "ノチニ", 5000),
    ("判明", "名詞,サ変接続,*,*", "ハンメイ", "ハンメイ", 0),
    ("罰", NOUN, "バツ", "バツ", 0),
    ("我", NOUN, "ワレ", "ワレ", 0),
    ("目", NOUN, "メ", "メ", 0),
    ("場", NOUN, "バ", "バ", 0),
    ("広告", NOUN, "コウコク", "コーコク", 0),
    ("会社", NOUN, "カイシャ", "カイシャ", 0),
    ("今日", "名詞,副詞可能,*,*", "キョウ", "キョー", 0),
    ("〇", NUMBER, "レイ", "レイ", 0),
    ("一", NUMBER, "イチ", "イチ", 0),
    ("五", NUMBER, "ゴ", "ゴ", 0),
    ("万", NUMBER, "マン", "マン", 0),
    ("億", NUMBER, "オク", "オク", 0),
    ("円", COUNTER, "エン", "エン", 0),
    ("ドル", COUNTER, "ドル", "ドル", 0),
    ("世紀", NOUN, "セイキ", "セイキ", 0),
    ("さん", "名詞,接尾,人名,*", "サン", "サン", 0),
    ("利益", NOUN, "リエキ", "リエキ", 0),
];

/// (表層形, 原形, 品詞, 読み, 発音, 活用型, 活用形)
const INFLECTED: &[(&str, &str, &str, &str, &str, &str, &str)] = &[
    (
        "当たる",
        "当たる",
        VERB,
        "アタル",
        "アタル",
        "五段・ラ行",
        "基本形",
    ),
    (
        "与える",
        "与える",
        VERB,
        "アタエル",
        "アタエル",
        "一段",
        "基本形",
    ),
    (
        "通す",
        "通す",
        VERB,
        "トオス",
        "トース",
        "五段・サ行",
        "基本形",
    ),
    (
        "忘れる",
        "忘れる",
        VERB,
        "ワスレル",
        "ワスレル",
        "一段",
        "基本形",
    ),
    (
        "留まる",
        "留まる",
        VERB,
        "トドマル",
        "トドマル",
        "五段・ラ行",
        "基本形",
    ),
    (
        "吹く",
        "吹く",
        VERB,
        "フク",
        "フク",
        "五段・カ行イ音便",
        "基本形",
    ),
    (
        "起こり",
        "起こる",
        VERB,
        "オコリ",
        "オコリ",
        "五段・ラ行",
        "連用形",
    ),
    (
        "得る",
        "得る",
        "動詞,非自立,*,*",
        "エル",
        "エル",
        "一段",
        "基本形",
    ),
    (
        "悪い",
        "悪い",
        "形容詞,自立,*,*",
        "ワルイ",
        "ワルイ",
        "形容詞・アウオ段",
        "基本形",
    ),
];

fn fixture() -> Fixture {
    let mut builder = DictBuilder::new();
    for &(surface, pos, reading, pronunciation, cost) in WORDS {
        builder.add_entry(DictEntry {
            surface: surface.into(),
            pos: pos.into(),
            base_form: surface.into(),
            reading: reading.into(),
            pronunciation: pronunciation.into(),
            cost,
            ..Default::default()
        });
    }
    for &(surface, base, pos, reading, pronunciation, kind, form) in INFLECTED {
        builder.add_entry(DictEntry {
            surface: surface.into(),
            pos: pos.into(),
            base_form: base.into(),
            reading: reading.into(),
            pronunciation: pronunciation.into(),
            conj_type: kind.into(),
            conj_form: form.into(),
            ..Default::default()
        });
    }
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("context-readings.hsd");
    builder
        .write_hsd(&path, &builder.write_options(), |_, _| {})
        .unwrap();
    let mut engine = Engine::default();
    engine.load_dictionary(&path).unwrap();
    Fixture {
        engine,
        analyzer: hasami::Analyzer::load(&path).unwrap(),
        _directory: directory,
    }
}

/// 発音・モーラ数・アクセント句・音素・ラベルが、同じ読みから作られていること。
/// xpected は長音符をモーラに展開した発音（コーコク → コオコク）
fn assert_speech(engine: &Engine, text: &str, expected: &str) {
    let mut nodes = engine.text_to_analyze(text).unwrap();
    assert_eq!(
        nodes
            .iter()
            .filter(|n| n.mora_count > 0)
            .map(|n| n.pronunciation.as_str())
            .collect::<String>(),
        expected,
        "{text}: {nodes:?}"
    );
    for node in &nodes {
        assert_eq!(node.mora_count, mora::count_mora(&node.pronunciation));
    }
    let phrases = engine.estimate_accent(&mut nodes);
    assert_eq!(
        phrases.iter().map(|p| p.mora_count).sum::<usize>(),
        mora::count_mora(expected),
        "{text}"
    );
    let phones = engine.text_to_phone_tones(text).unwrap();
    assert_eq!(phones, engine.extract_phone_tones(&nodes, &phrases));
    assert_eq!(
        phones
            .iter()
            .filter(|p| !matches!(p.phone.as_str(), "sil" | "pau"))
            .map(|p| p.phone.as_str())
            .collect::<Vec<_>>(),
        phoneme::katakana_to_phonemes(expected),
        "{text}"
    );
    let labels = engine.text_to_labels(text).unwrap();
    // HTSは無声化した母音をI/Uで表す。PhoneToneと照合するときだけ字種をそろえる。
    let label_phones: Vec<_> = labels
        .iter()
        .map(|label| {
            let phone = label.split_once('-').unwrap().1.split_once('+').unwrap().0;
            match phone {
                "I" => "i",
                "U" => "u",
                _ => phone,
            }
        })
        .collect();
    assert_eq!(
        label_phones,
        phones.iter().map(|p| p.phone.as_str()).collect::<Vec<_>>(),
        "{text}"
    );
}

#[test]
fn readings_selected_from_neighboring_words_reach_speech() {
    let f = fixture();
    for (text, expected) in [
        // 機能語との並びで決まる読みと、同じ字の元の読み
        ("何の話", "ナンノハナシ"),
        ("何が", "ナニガ"),
        ("何百人", "ナンビャクニン"),
        ("こんな風に", "コンナフウニ"),
        ("風が吹く", "カゼガフク"),
        ("二人の間に", "フタリノアイダニ"),
        ("間が悪い", "マガワルイ"),
        ("後に判明", "ノチニハンメイ"),
        // 成句
        ("罰が当たる", "バチガアタル"),
        ("罰を与える", "バツヲアタエル"),
        ("我を通す", "ガヲトオス"),
        ("我を忘れる", "ワレヲワスレル"),
        ("目に留まる", "メニトマル"),
        ("場に留まる", "バニトドマル"),
        // 複合語の後ろの要素と補助動詞
        ("広告会社", "コオコクガイシャ"),
        ("今日会社に", "キョオカイシャニ"),
        ("起こり得る", "オコリウル"),
        ("利益を得る", "リエキヲエル"),
    ] {
        assert_speech(&f.engine, text, expected);
    }
}

#[test]
fn merged_placeholders_and_scaled_numerals_reach_speech() {
    let mut f = fixture();
    for (text, expected) in [
        ("〇〇さん", "マルマルサン"),
        ("五〇〇〇万ドル", "ゴセンマンドル"),
        ("一億五〇〇〇万円", "イチオクゴセンマンエン"),
        ("一世紀", "イッセイキ"),
    ] {
        assert_speech(&f.engine, text, expected);
    }
    // 合成した語は 1 語のまま入力トークンになり、元の入力の範囲と読みを保つ
    let tokens = f.analyzer.try_tokenize("〇〇さん").unwrap();
    assert_eq!(tokens.len(), 2);
    let placeholder = InputToken::from(tokens[0].clone());
    assert_eq!(placeholder.surface, "〇〇");
    assert_eq!(placeholder.reading, "マルマル");
    assert_eq!(placeholder.pronunciation, "マルマル");
    assert_eq!(
        (placeholder.pos.as_str(), placeholder.pos_detail1.as_str()),
        ("名詞", "一般")
    );
    let tokens = f.analyzer.try_tokenize("一億五〇〇〇万円").unwrap();
    assert_eq!(tokens.len(), 2);
    let number = InputToken::from(tokens[0].clone());
    assert_eq!(number.surface, "一億五〇〇〇万");
    assert_eq!(number.reading, "イチオクゴセンマン");
    assert_eq!(
        (number.pos.as_str(), number.pos_detail1.as_str()),
        ("名詞", "数")
    );
}
