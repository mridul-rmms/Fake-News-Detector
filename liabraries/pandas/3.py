text = "apple banana apple cherry banana apple"
count =0
l=text.split(" ")
s=set(l)
c=[]
for i in s:
    for j in l:
        if j==i:
            count+=1
    c.append(count)
    count=0
l=list(s)
d=dict()
for i in range (0,len(l)):
    d[l[i]]=c[i]
print(d)