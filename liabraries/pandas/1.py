d1 = {"a": 10, "b": 20}
d2 = {"a": 5, "c": 15}
d={}
for i in d1.keys():
    d[i]=d1[i]
    
for j in d.keys():
    for k in d2.keys():
        if j==k:
            d[j]=d[j]+d2[k]
        else:
            pass
        
print(d)


