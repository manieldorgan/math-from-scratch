# simple dot product
def dProd(x,y):
    sum = 0
    
    if len(x) == len(y):
        for i in range(len(x)):
            sum += x[i]*y[i]
    else:
        sum = "undefined"
    
    return sum
