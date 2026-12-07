def accuracy(y_true, y_pred):
    correct = 0
    for true, pred in zip(y_true, y_pred):
        if true == pred:
            correct += 1
    
    return correct/len(y_true)

def mean_abs_error(y_true, y_pred):
    error = []
    for true, pred in zip( y_true, y_pred ):
        error.append( abs(true - pred) )
    total = 0
    for i in range(len(error)):
        total += error[i]
    return total/len(error)

def over_routing_rate(y_true, y_pred):
    over_count = 0
    for true, pred in zip( y_true, y_pred ):
        if pred > true:
            over_count += 1
    return over_count/len(y_true)

def under_routing_rate(y_true, y_pred):
    under_count = 0
    for true, pred in zip( y_true, y_pred ):
        if pred < true:
            under_count += 1
    return under_count/len(y_true)

def print_metrics( title: str, x, pred ):
    print(f"------{title}------")
    print(f"Accuracy: {accuracy(x, pred):.3f}")
    print(f"MAE: {mean_abs_error(x, pred):.3f}")
    print(f"Under rate: {under_routing_rate(x, pred):.3f}")
    print(f"Over rate: {over_routing_rate(x, pred):.3f}")
    
def confusion_matrix(y_true, y_pred):
    matrix = []
    for i in range(4):
        matrix.append([0] * 4)
    
    for t, p in zip(y_true, y_pred):
        matrix[t - 1][p - 1] += 1
        
    return matrix
    
def main():
    y_true = [1, 2, 3, 4]
    y_pred = [1, 2, 4, 4]
    print( accuracy(y_true, y_pred) )
    print( mean_abs_error( y_true, y_pred ) )

if __name__ == "__main__":
    main()