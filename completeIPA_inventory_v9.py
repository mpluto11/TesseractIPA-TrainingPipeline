# !/usr/bin/env python3
# IPA Inventory for Tesseract-IPA training


INVENTORY_GROUPS = [
    # Coptic letters
    ("coptic_letters", "ϙ ϛ ϝ ϟ ϡ ϣ ϥ ϧ ϩ ϫ ϭ ϯ ϸ ϻ"),
    
    # Combining diacritics - alphabetically organized
    ("diacritics_ext_combining", "◌ͣ ◌ͤ ◌ͥ ◌ͦ ◌ͧ ◌ͨ ◌ͩ ◌ͪ ◌ͫ ◌ͬ ◌ͭ ◌ͮ ◌ͯ"),
    ("diacritics_extipa_ext_combining", "◌᷊ ◌ᷓ ◌ᷔ ◌ᷕ ◌ᷖ ◌ᷗ ◌ᷘ ◌ᷙ ◌ᷚ ◌ᷜ ◌ᷝ ◌ᷠ ◌ᷣ ◌ᷤ ◌ᷥ ◌ᷦ ◌ᷧ ◌ᷨ ◌ᷩ ◌ᷪ ◌ᷫ ◌ᷬ ◌ᷭ ◌ᷮ ◌ᷯ ◌ᷰ ◌ᷱ ◌ᷲ ◌ᷳ ◌ᷴ"),
    ("diacritics_extipa_rare_combining", "◌᪰ ◌᪱ ◌᪲ ◌᪳ ◌᪴ ◌᪵ ◌᪶ ◌᪷ ◌᪸ ◌᪹ ◌᪺ ◌᪻ ◌᪼ ◌᪽ ◌᪾ ◌᫁ ◌᫂ ◌᫃ ◌᫄ ◌᫅ ◌᫆ ◌᫇ ◌᫈ ◌᫉ ◌᫊ ◌᫋ ◌ᪿ ◌ᫀ ◌ᫌ ◌ᫍ ◌ᫎ"),
    ("diacritics_extipa_super_combining", "◌᷀ ◌᷁ ◌᷂ ◌᷃ ◌᷄ ◌᷅ ◌᷆ ◌᷇ ◌᷈ ◌᷉ ◌᷋ ◌᷌ ◌᷍ ◌᷎ ◌᷏ ◌᷐ ◌᷑ ◌᷒ ◌᷵ ◌᷶ ◌᷷ ◌᷸ ◌᷹ ◌᷺ ◌᷻ ◌᷼ ◌᷽ ◌᷾ ◌᷿"),
    ("diacritics_length_combining", "◌̅ ◌̍ ◌̎ ◌̐ ◌̑"),
    ("diacritics_manner_above_combining", "◌̕ ◌̛ ◌̖ ◌̗ ◌̓ ◌̔ ◌̇ ◌̚"),  
    ("diacritics_manner_combining", "◌̩ ◌̯ ◌̰ ◌̴ ◌̤ ◌̥ ◌̦ ◌̧ ◌̪ ◌̬ ◌̭ ◌̮ ◌̱ ◌ͅ ◌̣ ◌̨"),
    ("diacritics_overlay_combining", "◌̵ ◌̶ ◌̷ ◌̸ ◌̲"),
    ("diacritics_place_combining", "◌̹ ◌̺ ◌̻ ◌̼ ◌̽ ◌̾ ◌̿ ◌̘ ◌̙ ◌̠ ◌̜ ◌̝ ◌̞ ◌̟"),
    ("diacritics_smallcaps_combining", "◌ᷛ ◌ᷞ ◌ᷟ ◌ᷡ ◌ᷢ"),  
    ("diacritics_tone_combining", "◌̀ ◌́ ◌̂ ◌̃ ◌̄ ◌̆ ◌̈ ◌̊ ◌̋ ◌̌ ◌̏ ◌͂"),
    
    # Greek letters
    # NOTE: visually similar codepoints have IPA-specific unicodes separate from their lookalikes
    ("greek_lower", "α γ δ ε ζ η θ ι κ λ μ ν ξ ο π ρ σ τ υ φ ψ ω"),
    ("greek_upper", "Α Β Γ Δ Ε Ζ Η Θ Ι Κ Λ Μ Ν Ξ Ο Π Ρ Σ Τ Υ Φ Χ Ψ Ω"),
    ("greek_caps_ext_base", "Ͱ Ͳ Ͷ Ϳ Ϗ Ϣ Ϥ Ϧ Ϩ Ϫ Ϭ Ϯ Ϸ Ϻ Ͻ Ͼ Ͽ"),
    ("greek_ext_misc_base", "ς ϗ Ϙ Ϛ Ϝ Ϟ Ϡ ϳ"),
    ("greek_letter_variants", "ϐ ϑ ϕ ϖ ϰ ϱ ϲ ϵ"),
    
    # IPA letters - core consonants and vowels
    ("ipa_affricates_historical", "ʣ ʤ ʥ ʦ ʧ ʨ ʩ"),
    ("ipa_cons_core", "ɡ ð ʃ ʒ β ɦ ɸ ŋ ɹ ɟ ɢ ʔ ɲ ɾ ɽ ʀ χ ʁ ħ ɬ ɮ ʋ ɻ ɭ ʎ ʟ ʈ ɖ ɰ ɱ ɳ ɴ ʂ ʐ ʕ ʙ ʝ ʡ ⱱ ɣ ɼ ʇ ʖ ʗ ʞ ʠ"),
    ("ipa_cons_extipa_basic", "ɥ ʜ ʢ ɕ ʑ ɺ ɧ ɚ ɝ ɫ ɿ ʅ ʮ ʯ ʪ ʫ ʬ ʭ ʍ ∅"),
    ("ipa_cons_extipa_vms", "𝼥 𝼦 𝼧 𝼨 𝼩 𝼪"),
    ("ipa_letters_historical", "ɷ ᴜ ɩ ᴀ ᴑ ƣ ʆ ʓ ꞷ"),
    ("ipa_letters_misc", "ƻ ϼ ƪ ƾ ϶"),
    ("ipa_letters_phonetic_ext", "ᴂ ᴈ ᴉ ᴒ ᴓ ᴔ ᴖ ᴗ ᴝ ᴞ ᴟ"),
    ("ipa_suprasegmentals", "ˈ ˌ ː ˑ . | ˥ ˦ ˧ ˨ ˩ ↑ ↓ ↗ ↘ ‖ ꜛ ꜜ"),
    ("ipa_vowels_core", "ɪ ɛ æ ɑ ɔ ə ɨ ʉ ɯ ʏ ʊ ø ɘ ɵ ɤ œ ɜ ɞ ʌ ɐ ɶ ɒ ʚ"),
    
    # Latin letters
    # NOTE: visually similar codepoints have IPA-specific unicodes separate from their lookalikes
    ("latin_ext_letters", "Ʀ ƿ ᴤ ᴥ Ŋ Æ Ø Ð Ɔ Ɯ Ʃ Ʒ"),
    ("latin_letter_variants", "ſ"),
    ("latin_cons_ext_base", "ƀ ƃ ƅ ƈ ƌ ƍ ƒ ƕ ƙ ƚ ƛ ƞ ƥ ƨ ƫ ƭ ƴ ƶ ƹ ƺ ƽ ǥ ȝ ȡ ȥ ȵ ȶ ȸ ȹ ȼ ȿ ɀ ɂ ɇ ɉ ɋ ɍ ɏ"),
    ("latin_caps_cons_ext_european_base", "Đ Ħ Ł Ŧ"),
    ("latin_caps_cons_ext_misc", "Ǥ Ƕ Ƿ Ỻ Ỽ Ỿ ẞ"),
    ("latin_caps_vowels_ext_misc", "Œ"),
    ("latin_caps_ext_african", "Ɓ Ƃ Ƅ Ƈ Ɖ Ɗ Ƌ Ǝ Ə Ɛ Ƒ Ɠ Ɣ Ɩ Ɨ Ƙ Ɲ Ɵ Ƣ Ƥ Ƨ Ƭ Ʈ Ʊ Ʋ Ƴ Ƶ Ƹ Ƽ"),
    ("latin_caps_ext_additional", "Ȝ Ƞ Ȣ Ȥ Ⱥ Ȼ Ƚ Ⱦ Ɂ Ƀ Ʉ Ʌ Ɇ Ɉ Ɋ Ɍ Ɏ"),
    ("latin_vowels_base_misc", "ı ǝ"),
    
    # Modifier letters (spacing - no combining equivalents)
    ("modifier_letters_caps_spaced", "ᴬ ᴭ ᴮ ᴯ ᴰ ᴱ ᴲ ᴳ ᴴ ᴵ ᴶ ᴷ ᴸ ᴹ ᴺ ᴻ ᴼ ᴽ ᴾ ᴿ ᵀ ᵁ ᵂ ᵸ"),
    ("modifier_letters_tone_spaced", "꜀ ꜁ ꜂ ꜃ ꜄ ꜅ ꜆ ꜇ ꜈ ꜉ ꜊ ꜋ ꜌ ꜍ ꜎ ꜏ ꜐ ꜑ ꜒ ꜓ ꜔ ꜕ ꜖ ꜗ ꜘ ꜙ ꜚ ꜝ ꜞ ꜟ"),
    ("diacritics_modifer_manner_spaced", "ˠ ʰ ʱ ʲ ʴ ʷ ˞ ˤ ʼ"),
    
    # Non-pulmonic consonants
    ("nonpulm", "ʘ ǀ ǃ ǂ ǁ ɓ ɗ ʄ ɠ ʛ"),
    
    # Roman letters
    ("roman_lower", "a b c d e f g h i j k l m n o p q r s t u v w x y z"),
    ("roman_upper", "A B C D E F G H I J K L M N O P Q R S T U V W X Y Z"),
    
    # Superscripts & subscripts (inherently spaced)
    ("ipa_cons_super_spaced", "ʳ ˡ ˢ ˣ ᵇ ᵈ ᵍ ᵎ ᵏ ᵐ ᵑ ᵖ ᵗ ᵛ ᵝ ᵞ ᵟ ᵠ ᵡ ᵦ ᵧ ᵨ ᵩ ᵪ ᵫ ᵬ ᵭ ᵮ ᵯ ᵰ ᵱ ᵲ ᵳ ᵴ ᵵ ᵶ ᵷ ᵹ ᵺ ᵼ ᵽ ᵿ"),  
    ("ipa_vowels_super_spaced", "ʵ ʸ ⁱ ᵃ ᵄ ᵅ ᵆ ᵉ ᵊ ᵋ ᵌ ᵒ ᵓ ᵔ ᵕ ᵘ ᵙ ᵚ ᵜ ᵢ ᵣ ᵤ ᵥ"),  
    ("ipa_vowels_sub_spaced", "ₐ ₑ ₒ ₓ ᶏ ᶐ ᶒ ᶓ ᶤ ᶥ"),  
    ("ipa_cons_sub_basic_spaced", "ₔ ₕ ₖ ₗ ₘ ₙ ₚ ₛ ₜ ᶜ ᶠ ᶢ ᶣ ᶦ ᶧ ᶫ ᶰ ᶸ"),  
    ("ipa_cons_sub_ext_spaced", "ᶀ ᶁ ᶂ ᶃ ᶄ ᶅ ᶆ ᶇ ᶈ ᶉ ᶊ ᶋ ᶌ ᶍ ᶎ ᶑ ᶔ ᶕ ᶖ ᶗ ᶘ ᶙ ᶚ ᶛ ᶝ ᶞ ᶟ ᶡ ᶨ ᶩ ᶪ ᶬ ᶭ ᶮ ᶯ ᶱ ᶲ ᶳ ᶴ ᶵ ᶶ ᶷ ᶹ ᶺ ᶻ ᶼ ᶽ ᶾ ᶿ"),  
    ("ipa_small_caps_spaced", "ʶ ᴁ ᴃ ᴄ ᴅ ᴆ ᴇ ᴊ ᴋ ᴌ ᴍ ᴎ ᴏ ᴐ ᴕ ᴘ ᴙ ᴚ ᴛ ᴠ ᴡ ᴢ ᴣ ᴦ ᴧ ᴨ ᴩ ᴪ ᴫ ᵻ ᵾ"),
    
    # Combining tie bars
    ("tie_diacritics", "◌͡◌ ◌͜◌ ◌‿◌"),
    
    # Modifier Letters (spacing) - require normalization review
    ("modifier_letters_spaced", "ʺ ʻ ʽ ʾ ʿ ˁ ˂ ˃ ˄ ˅ ˉ ˊ ˋ ˍ ˎ ˏ ˔ ˕ ˖ ˗ ˟ ˪ ˫ ˬ ˭ ˮ ˯ ˰ ˱ ˲ ˴ ˵ ˶ ˷ ˸ ˹ ˺ ˻ ˼ ˽ ˾ ˿"),
    
    # Historical diacritics (non-combining) - require normalization
    ("historical_diacritics_spaced", "˘ ˛ ¯ ´ ˙ ˝ ˇ ˆ ˜ ¨ ¸"),
    ("historical_supras_spaced", "˳ ˒ ˓ ˀ"),
]
# Confusables training groups (visually similar only, not identical unicode variants)
CONFUSABLES_INVENTORY = [
    # Latin-IPA-Greek lowercase variants (visually distinct shapes)
    ("confusable_001_i_variants", "i ı ɩ ɪ"),
    ("confusable_002_I_vertical", "I l | Ɩ ǀ"),
    ("confusable_003_o_variants", "o ᴏ"),
    ("confusable_004_p_rho", "p ρ ϱ"),
    ("confusable_005_y_gamma", "y ɣ ʏ"),
    ("confusable_006_g_variants", "g ɡ"),
    ("confusable_007_u_upsilon", "u ʋ ᴜ"),
    ("confusable_010_a_alpha", "a ɑ"),
    ("confusable_011_c_lunate", "c ϲ"),
    ("confusable_012_f_long_s", "f ſ ƒ"),
    ("confusable_013_v_nu", "v ᴠ"),
    ("confusable_014_w_turned_m", "w ɯ ᴡ"),
    ("confusable_016_phi_variants", "ɸ φ ϕ"),
    ("confusable_020_pi_variants", "π ϖ"),
    ("confusable_021_beta_variants", "β ϐ"),
    ("confusable_022_theta_variants", "θ ϑ"),
    ("confusable_023_kappa_variants", "κ ϰ"),
    ("confusable_039_b_variants", "b ƀ"),
    ("confusable_046_schwa_variants", "ǝ ə e"),
    ("confusable_047_ezh_variants", "ȝ ʒ"),
    ("confusable_049_open_o_variants", "ɔ ᴐ"),
    ("confusable_050_open_e_variants", "ɜ ᴈ"),
    ("confusable_051_turned_v_variants", "ʌ ᴧ"),
    ("confusable_052_turned_w_m", "ʍ ᴍ m"),
    ("confusable_053_pharyngeal_variants", "ˁ ˤ"),
    ("confusable_054_final_sigma", "ς ϛ"),
    ("confusable_056_omega_variants", "ω ꞷ"),
    ("confusable_070_epsilon_variants", "ɛ ε"),
    ("confusable_079_d_topbar", "ƌ d"),
    ("confusable_080_l_bar", "ƚ l"),
    ("confusable_081_lambda_variants", "ƛ λ"),
    ("confusable_082_c_curl", "ȼ c"),
    ("confusable_083_glottal_variants", "ɂ ʔ"),
    ("confusable_085_rho_variants", "ρ ϱ"),
    
    # Cross-case IPA/Latin extended
    ("confusable_065_eng_case", "ŋ Ŋ"),
    ("confusable_066_ash_case", "æ Æ"),
    ("confusable_067_o_slash_case", "ø Ø"),
    ("confusable_068_eth_case", "ð Ð"),
    ("confusable_069_ezh_case", "ʒ Ʒ"),
    ("confusable_074_d_stroke_eth", "Đ Ð"),
    ("confusable_044_open_o", "Ɔ Ͻ"),
    ("confusable_045_esh_sigma", "Ʃ Σ"),
    ("confusable_048_turned_v_lambda", "Ʌ Λ"),
    
    # Combining diacritics (visually similar marks)
    ("confusable_017_breve_caron", "◌̆ ◌̌"),
    ("confusable_018_cedilla_variants", "◌̦ ◌̧"),
    ("confusable_110_circumflex_variants", "◌̂ ◌̑"),
    ("confusable_111_tilde_variants", "◌̃ ◌͂"),
    ("confusable_112_macron_variants", "◌̄ ◌̅"),
    ("confusable_114_comma_variants", "◌̓ ◌̕"),
    ("confusable_115_retracted_variants", "◌̠ ◌̱"),
    ("confusable_116_strikethrough_variants", "◌̵ ◌̶"),
    ("confusable_117_slash_variants", "◌̷ ◌̸"),
    ("confusable_118_dot_position", "◌̇ ◌̣"),
    ("confusable_119_diaeresis_double_acute", "◌̈ ◌̋"),
    ("confusable_120_acute_grave", "◌́ ◌̀"),
    ("confusable_121_breathy_voiceless", "◌̤ ◌̥"),
    ("confusable_122_voiced_unvoiced", "◌̬ ◌̭"),
    ("confusable_123_rounded_variants", "◌̜ ◌̝"),
    ("confusable_124_raised_lowered", "◌̝ ◌̞"),
]


INVENTORY_NOTATIONS = [
    ("notation_brackets", "\u005b \u005d / ( ) \u007b \u007d < > ⟨ ⟩ ⟦ ⟧"),
    ("notation_quotes", "\u00ab \u00bb \u0027 \u0022 \u201c \u0027 \u201d \u201d"),
    ("notation_separators", ", ; : - · _  # – — ‧"),
    ("notation_arrows", "→ ← ↔ ⇒ ⇔"),
    ("notation_math_ops", "+ − × ÷ = ≠ ≥ ≤ ~ ≈ ∼"),
    ("notation_digits", "0 1 2 3 4 5 6 7 8 9"),
    ("notation_superscript_digits", "⁰ ¹ ² ³ ⁴ ⁵ ⁶ ⁷ ⁸ ⁹"),
    ("notation_subscript_digits", "₀ ₁ ₂ ₃ ₄ ₅ ₆ ₇ ₈ ₉"),
    ("notation_misc", "§ ¶ ° % \u005c † ‡ • ‰ ′ ″ ‴ ‵ ※"),
    ("notation_math_operators_spaced", "₊ ₋ ₌ ₍ ₎ ⁺ ⁻ ⁼ ⁽ ⁾ ◌"),
]


# Word generation character pools (vowels/consonants separated for synthetic text)
INVENTORY_WORD_GEN = [
    ("vowels_lowercase", "a e i o u α ε η ι ο υ ω ɪ ɛ æ ɑ ɔ ə ɨ ʉ ɯ ʏ ʊ ø ɘ ɵ ɤ œ ɜ ɞ ʌ ɐ ɶ ɒ ʚ ı ǝ ɷ ᴜ ɩ ᴀ ᴑ ꞷ ᴂ ᴈ ᴉ ᴒ ᴓ ᴔ ᴖ ᴗ ᴝ ᴟ"),
    ("vowels_uppercase", "A E I O U Α Ε Η Ι Ο Υ Ω Æ Ø Ɔ Ɯ Œ Ǝ Ə Ɛ Ɩ Ɨ Ɵ Ʊ Ʋ Ȣ Ⱥ Ʉ Ʌ Ɇ Ɋ Ɏ"),

    ("consonants_lowercase", "b c d f g h j k l m n p q r s t v w x y z β γ δ ζ θ κ λ μ ν ξ π ρ σ τ φ χ ψ ς ϳ ϙ ϛ ϝ ϟ ϡ ϣ ϥ ϧ ϩ ϫ ϭ ϯ ϸ ϻ ɡ ð ʃ ʒ ɦ ɸ ŋ ɹ ɟ ɢ ʔ ɲ ɾ ɽ ʀ χ ʁ ħ ɬ ɮ ʋ ɻ ɭ ʎ ʟ ʈ ɖ ɰ ɱ ɳ ɴ ʂ ʐ ʕ ʙ ʝ ʡ ⱱ ɣ ɼ ʇ ʖ ʗ ʞ ʠ ɥ ʜ ʢ ɕ ʑ ɺ ɧ ɚ ɝ ɫ ɿ ʅ ʮ ʯ ʪ ʫ ʬ ʭ ʍ ∅ ƀ ƃ ƅ ƈ ƌ ƍ ƒ ƕ ƙ ƚ ƛ ƞ ƥ ƨ ƫ ƭ ƴ ƶ ƹ ƺ ƽ ǥ ȝ ȡ ȥ ȵ ȶ ȸ ȹ ȼ ȿ ɀ ɂ ɇ ɉ ɋ ɍ ɏ ƿ ᴤ ᴥ 𝼥 𝼦 𝼧 𝼨 𝼩 𝼪 ʣ ʤ ʥ ʦ ʧ ʨ ʩ ƣ ʆ ʓ ƻ ϼ ƪ ƾ ϶ ϗ ʘ ǀ ǃ ǂ ǁ ɓ ɗ ʄ ɠ ʛ ᴞ"),
    ("consonants_uppercase", "B C D F G H J K L M N P Q R S T V W X Y Z Β Γ Δ Ζ Θ Κ Λ Μ Ν Ξ Π Ρ Σ Τ Φ Χ Ψ Ͱ Ͳ Ͷ Ϳ Ϗ Ϙ Ϛ Ϝ Ϟ Ϡ Ϣ Ϥ Ϧ Ϩ Ϫ Ϭ Ϯ Ϸ Ϻ Ͻ Ͼ Ͽ Ʀ Ŋ Ð Ʃ Ʒ Đ Ħ Ł Ŧ Ǥ Ƕ Ƿ Ỻ Ỽ Ỿ ẞ Ɓ Ƃ Ƅ Ƈ Ɖ Ɗ Ƌ Ƒ Ɠ Ɣ Ƙ Ɲ Ƣ Ƥ Ƨ Ƭ Ʈ Ƴ Ƶ Ƹ Ƽ Ȝ Ƞ Ȥ Ȼ Ƚ Ⱦ Ɂ Ƀ Ɉ Ɍ"),
    
    # Combining diacritics stored as Unicode escapes (without placeholder ◌) for normalization safety
    ("combining_diacritics_all", "\U00000363 \U00000364 \U00000365 \U00000366 \U00000367 \U00000368 \U00000369 \U0000036A \U0000036B \U0000036C \U0000036D \U0000036E \U0000036F \U00001DCA \U00001DD3 \U00001DD4 \U00001DD5 \U00001DD6 \U00001DD7 \U00001DD8 \U00001DD9 \U00001DDA \U00001DDC \U00001DDD \U00001DE0 \U00001DE3 \U00001DE4 \U00001DE5 \U00001DE6 \U00001DE7 \U00001DE8 \U00001DE9 \U00001DEA \U00001DEB \U00001DEC \U00001DED \U00001DEE \U00001DEF \U00001DF0 \U00001DF1 \U00001DF2 \U00001DF3 \U00001DF4 \U00001AB0 \U00001AB1 \U00001AB2 \U00001AB3 \U00001AB4 \U00001AB5 \U00001AB6 \U00001AB7 \U00001AB8 \U00001AB9 \U00001ABA \U00001ABB \U00001ABC \U00001ABD \U00001ABE \U00001AC1 \U00001AC2 \U00001AC3 \U00001AC4 \U00001AC5 \U00001AC6 \U00001AC7 \U00001AC8 \U00001AC9 \U00001ACA \U00001ACB \U00001ABF \U00001AC0 \U00001ACC \U00001ACD \U00001ACE \U00001DC0 \U00001DC1 \U00001DC2 \U00001DC3 \U00001DC4 \U00001DC5 \U00001DC6 \U00001DC7 \U00001DC8 \U00001DC9 \U00001DCB \U00001DCC \U00001DCD \U00001DCE \U00001DCF \U00001DD0 \U00001DD1 \U00001DD2 \U00001DF5 \U00001DF6 \U00001DF7 \U00001DF8 \U00001DF9 \U00001DFA \U00001DFB \U00001DFC \U00001DFD \U00001DFE \U00001DFF \U00000305 \U0000030D \U0000030E \U00000310 \U00000311 \U00000315 \U0000031B \U00000316 \U00000317 \U00000313 \U00000314 \U00000307 \U0000031A \U00000329 \U0000032F \U00000330 \U00000334 \U00000324 \U00000325 \U00000326 \U00000327 \U0000032A \U0000032C \U0000032D \U0000032E \U00000331 \U00000345 \U00000323 \U00000328 \U00000335 \U00000336 \U00000337 \U00000338 \U00000332 \U00000339 \U0000033A \U0000033B \U0000033C \U0000033D \U0000033E \U0000033F \U00000318 \U00000319 \U00000320 \U0000031C \U0000031D \U0000031E \U0000031F \U00001DDB \U00001DDE \U00001DDF \U00001DE1 \U00001DE2 \U00000300 \U00000301 \U00000302 \U00000303 \U00000304 \U00000306 \U00000308 \U0000030A \U0000030B \U0000030C \U0000030F \U00000342"),

    ("tie_diacritics", "\U00000361 \U0000035C \U0000203F"),
    ("ipa_suprasegmentals", "ˈ ˌ ː ˑ . | ˥ ˦ ˧ ˨ ˩ ↑ ↓ ↗ ↘ ‖ ꜛ ꜜ ꜀ ꜁ ꜂ ꜃ ꜄ ꜅ ꜆ ꜇ ꜈ ꜉ ꜊ ꜋ ꜌ ꜍ ꜎ ꜏ ꜐ ꜑ ꜒ ꜓ ꜔ ꜕ ꜖ ꜗ ꜘ ꜙ ꜚ ꜝ ꜞ ꜟ"),
    ("modifiers_spaced", "ˠ ʰ ʱ ʲ ʴ ʷ ˞ ˤ ʼ ˀ ˁ ʺ ʻ ʽ ʾ ʿ ˂ ˃ ˄ ˅ ˉ ˊ ˋ ˍ ˎ ˏ ˔ ˕ ˖ ˗ ˟ ˪ ˫ ˬ ˭ ˮ ˯ ˰ ˱ ˲ ˴ ˵ ˶ ˷ ˸ ˹ ˺ ˻ ˼ ˽ ˾ ˿ ˘ ˛ ¯ ´ ˙ ˝ ˇ ˆ ˜ ¨ ¸ ˳ ˒ ˓"),
    ("superscripts_spaced", "ʳ ˡ ˢ ˣ ᵇ ᵈ ᵍ ᵎ ᵏ ᵐ ᵑ ᵖ ᵗ ᵛ ᵝ ᵞ ᵟ ᵠ ᵡ ᵦ ᵧ ᵨ ᵩ ᵪ ᵫ ᵬ ᵭ ᵮ ᵯ ᵰ ᵱ ᵲ ᵳ ᵴ ᵵ ᵶ ᵷ ᵹ ᵺ ᵼ ᵽ ᵿ ʵ ʸ ⁱ ᵃ ᵄ ᵅ ᵆ ᵉ ᵊ ᵋ ᵌ ᵒ ᵓ ᵔ ᵕ ᵘ ᵙ ᵚ ᵜ ᵢ ᵣ ᵤ ᵥ ᴬ ᴭ ᴮ ᴯ ᴰ ᴱ ᴲ ᴳ ᴴ ᴵ ᴶ ᴷ ᴸ ᴹ ᴺ ᴻ ᴼ ᴽ ᴾ ᴿ ᵀ ᵁ ᵂ ᵸ"),
    ("subscripts_spaced", "ₐ ₑ ₒ ₓ ᶏ ᶐ ᶒ ᶓ ᶤ ᶥ ₔ ₕ ₖ ₗ ₘ ₙ ₚ ₛ ₜ ᶜ ᶠ ᶢ ᶣ ᶦ ᶧ ᶫ ᶰ ᶸ ᶀ ᶁ ᶂ ᶃ ᶄ ᶅ ᶆ ᶇ ᶈ ᶉ ᶊ ᶋ ᶌ ᶍ ᶎ ᶑ ᶔ ᶕ ᶖ ᶗ ᶘ ᶙ ᶚ ᶛ ᶝ ᶞ ᶟ ᶡ ᶨ ᶩ ᶪ ᶬ ᶭ ᶮ ᶯ ᶱ ᶲ ᶳ ᶴ ᶵ ᶶ ᶷ ᶹ ᶺ ᶻ ᶼ ᶽ ᶾ ᶿ"),
    ("smallcaps_spaced", "ʶ ᴁ ᴃ ᴄ ᴅ ᴆ ᴇ ᴊ ᴋ ᴌ ᴍ ᴎ ᴏ ᴐ ᴕ ᴘ ᴙ ᴚ ᴛ ᴠ ᴡ ᴢ ᴣ ᴦ ᴧ ᴨ ᴩ ᴪ ᴫ ᵻ ᵾ"),    
]


# to be excluded from training corpus & inventory until very late, if at all
INVENTORY_PRECOMP = [
    # LATIN LOWERCASE PRECOMPOSED
    ("latin_cons_precomp", "ǧ ǩ ǯ ǵ ȟ"),
    ("latin_cons_precomp_european", "ŵ ŷ ź ż ž"),
    # LATIN EXTENDED LIGATURES & SPECIAL FORMS PRECOMPOSED (mixed case)
    ("latin_ext_ligatures_misc_precomp", "Ĳ Ŀ ĳ ẚ"),
    ("latin_vowels_precomp_european_basic", "ā ă ą ē ĕ ė ę ě ĩ ī ĭ į ō ŏ ő ũ ū ŭ ů ű ų"),
    ("latin_vowels_precomp_european_ext", "Ǎ ǎ ǐ ǒ ǔ ǖ ǘ ǚ ǜ ǟ ǡ ǣ ǫ ǭ ǽ ǿ ȁ ȃ ȅ ȇ ȉ ȋ ȍ ȏ ȑ ȓ ȕ ȗ ȧ ȩ ȫ ȭ ȯ ȱ ȳ"),
    ("latin_vowels_precomp_dotted", "ḁ ḕ ḗ ḙ ḛ ḝ ḭ ḯ ṍ ṏ ṑ ṓ ẁ ẃ ẅ ẇ ẉ ẏ ẘ ẙ"),
    ("latin_vowels_precomp_vietnamese", "ạ ả ấ ầ ẩ ẫ ậ ắ ằ ẳ ẵ ặ ẹ ẻ ẽ ế ề ể ễ ệ ỉ ị ọ ỏ ố ồ ổ ỗ ộ ớ ờ ở ỡ ợ ụ ủ ứ ừ ử ữ ự ỳ ỵ ỷ ỹ"),
    
    # LATIN CAPITALS PRECOMPOSED
    ("latin_caps_cons_ext_european_precomp", "Ć Ĉ Ċ Č Ď Ĝ Ğ Ġ Ģ Ĥ Ĵ Ķ Ĺ Ļ Ľ Ń Ņ Ň Ŕ Ŗ Ř Ś Ŝ Ş Š Ţ Ť Ŵ Ŷ Ÿ Ź Ż Ž"),
    ("latin_caps_vowels_ext_european_precomp", "Ā Ă Ą Ē Ĕ Ė Ę Ě Ĩ Ī Ĭ Į İ Ō Ŏ Ő Ũ Ū Ŭ Ů Ű Ų"),
    ("latin_caps_ext_slavic_precomp", "Ǐ Ǒ Ǔ Ǖ Ǘ Ǚ Ǜ Ǟ Ǡ Ǣ Ǧ Ǩ Ǫ Ǭ Ǯ Ǵ Ǹ Ǻ Ǽ Ǿ"),
    ("latin_caps_ext_vietnamese_precomp", "Ạ Ả Ấ Ầ Ẩ Ẫ Ậ Ắ Ằ Ẳ Ẵ Ặ Ẹ Ẻ Ẽ Ế Ề Ể Ễ Ệ Ỉ Ị Ọ Ỏ Ố Ồ Ổ Ỗ Ộ Ớ Ờ Ở Ỡ Ợ Ụ Ủ Ứ Ừ Ử Ữ Ự Ỳ Ỵ Ỷ Ỹ"),
    ("latin_caps_ext_african_precomp", "Ơ Ư"),
    ("latin_caps_ext_additional_precomp", "Ȁ Ȃ Ȅ Ȇ Ȉ Ȋ Ȍ Ȏ Ȑ Ȓ Ȕ Ȗ Ș Ț Ȟ Ȧ Ȩ Ȫ Ȭ Ȯ Ȱ Ȳ"),
    ("latin_caps_ext_dotted_precomp", "Ḁ Ḃ Ḅ Ḇ Ḉ Ḋ Ḍ Ḏ Ḑ Ḓ Ḕ Ḗ Ḙ Ḛ Ḝ Ḟ Ḡ Ḣ Ḥ Ḧ Ḩ Ḫ Ḭ Ḯ Ḱ Ḳ Ḵ Ḷ Ḹ Ḻ Ḽ Ḿ Ṁ Ṃ Ṅ Ṇ Ṉ Ṋ Ṍ Ṏ Ṑ Ṓ Ṕ Ṗ Ṙ Ṛ Ṝ Ṟ Ṡ Ṣ Ṥ Ṧ Ṩ Ṫ Ṭ Ṯ Ṱ Ṳ Ṵ Ṷ Ṹ Ṻ Ṽ Ṿ Ẁ Ẃ Ẅ Ẇ Ẉ Ẋ Ẍ Ẏ Ẑ Ẓ Ẕ"),
    
    # GREEK PRECOMPOSED
    ("greek_vowels_precomp", "ΐ ά έ ή ί ΰ ϊ ϋ ό ύ ώ"),
    ("greek_ext_precomp", "Ά Έ Ή Ί Ό Ύ Ώ Ϊ Ϋ ΅ ϓ ϔ ͺ ΄ ϒ ϴ Ϲ"),
    
    # LATIN EXTENDED DIGRAPHS/LIGATURES - ALL PRECOMPOSED
    ("latin_slavic_ligatures_upper_precomp", "Ǆ Ǉ Ǌ Ǳ"),
    ("latin_slavic_ligatures_title_precomp", "ǅ ǈ ǋ ǲ"),
    ("latin_slavic_ligatures_lower_precomp", "ǆ ǉ ǌ ǳ"),
]
