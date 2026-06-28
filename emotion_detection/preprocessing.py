import re

# Curated list of common Gujarati stopwords
GUJARATI_STOPWORDS = {
    'અને', 'કે', 'તો', 'પણ', 'જ', 'છે', 'હતું', 'હતા', 'હતી', 'છો', 'હું', 
    'અમે', 'તમે', 'તેઓ', 'તે', 'એ', 'આ', 'તેમણે', 'કરે', 'કરી', 'કરવા', 
    'માટે', 'પર', 'થી', 'દ્વારા', 'સાથે', 'દરેક', 'બધા', 'કોઈ', 'કોઈપણ', 
    'કેટલાક', 'તેમ', 'નથી', 'તેના', 'તેમની', 'તેમના', 'તેણી', 'મારું', 'અમારું',
    'તમારું', 'તેનું', 'આપણું', 'આપણે', 'જ્યારે', 'ત્યારે', 'જે', 'તે', 'કેમ',
    'ક્યાં', 'કેવી', 'કેવો', 'કેટલું', 'કયું', 'કોણ', 'કોણે', 'કઈ', 'નહીં',
    'નહિ', 'ના', 'હા', 'અથવા', 'પરંતુ', 'જો', 'તો', 'પછી', 'પહેલાં', 'પહેલા',
    'સુધી', 'વચ્ચે', 'નીચે', 'ઉપર', 'સામે', 'પાછળ', 'અંદર', 'બહાર', 'પાસે',
    'જોડે', 'વિશે', 'જેમ', 'તેમજ', 'અહીં', 'ત્યાં'
}

def clean_text(text):
    """
    Cleans text by removing English letters, numbers, punctuation,
    and extra whitespaces, leaving only Gujarati script characters.
    """
    if not isinstance(text, str):
        return ""
    
    # Keep only Gujarati unicode range (\u0A80-\u0AFF) and spaces
    # Gujarati characters are in the range 0A80 to 0AFF
    cleaned = re.sub(r'[^\u0A80-\u0AFF\s]', ' ', text)
    
    # Remove extra spaces
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned

def tokenize(text):
    """
    Splits text into individual tokens/words.
    """
    return text.split()

def remove_stopwords(tokens):
    """
    Removes common Gujarati stopwords from a list of tokens.
    """
    return [token for token in tokens if token not in GUJARATI_STOPWORDS]

def preprocess_text(text):
    """
    Full pipeline: Clean text -> Tokenize -> Remove Stopwords -> Rejoin
    """
    cleaned = clean_text(text)
    tokens = tokenize(cleaned)
    filtered_tokens = remove_stopwords(tokens)
    return " ".join(filtered_tokens)
