from utils.translator import translate_text

text = "Bonjour"

print(translate_text(text, "en"))
print(translate_text("Hello", "fr"))
print(translate_text("Hello", "ml"))

print(translate_text("Hello", "fr"))