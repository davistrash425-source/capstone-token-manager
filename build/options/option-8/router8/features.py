def message_features( text ):
    return{
        "word_n": len(text.split()),
        "has_code_block": 1 if "```" in text else 0,
        "has_question": 1 if "?" in text else 0
    }
    
def build_table( rows ):
    X = []
    y = []
    
    for row in rows:
        X.append( list(message_features(row["message"]).values()) )
        y.append( row["tier"] )
        
    return X, y

def build_nvidia_table( rows ):
    X = []
    y = []
    for row in rows:
        X.append(list(row["features"].values()))
        y.append(row["tier"])
        
    return X, y