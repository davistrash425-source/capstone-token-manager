def pick_tier( probs, threshold ):
    for i in range( 1, len(probs) + 1):
        if sum(probs[i:]) <= threshold:
            return i