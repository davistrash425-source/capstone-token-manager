
def message_features( text ):
    return{
        "word_n": len(text.split()),
        "has_code_block": 1 if "```" in text else 0,
        "has_question": 1 if "?" in text else 0
    }