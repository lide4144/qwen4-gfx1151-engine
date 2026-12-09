import csv,collections,sys,glob
d=sys.argv[1]
f=glob.glob(d+"/trace/*/*_kernel_trace.csv")+glob.glob(d+"/trace/*_kernel_trace.csv")
rows=list(csv.DictReader(open(f[0])))
agg=collections.defaultdict(lambda:[0,0.0])
for r in rows:
    n=r["Kernel_Name"]; t=(int(r["End_Timestamp"])-int(r["Start_Timestamp"]))/1e3
    key=(n[:58], r["Grid_Size_X"])
    a=agg[key]; a[0]+=1; a[1]+=t
tot=sum(v[1] for v in agg.values())
passes=sum(v[0] for k,v in agg.items() if k[0].startswith("qwen4_histogram"))
gu=sum(v[1] for k,v in agg.items() if "mul_mat_q<(ggml_type)12," in k[0] and k[1]=="256")
dn4=sum(v[1] for k,v in agg.items() if "mul_mat_q<(ggml_type)12," in k[0] and k[1]=="1024")
dn6=sum(v[1] for k,v in agg.items() if "mul_mat_q<(ggml_type)14," in k[0])
red=sum(v[1] for k,v in agg.items() if "moe_weighted_reduction" in k[0])
swi=sum(v[1] for k,v in agg.items() if "layout0, false, true" in k[0] or "layout1, false, true" in k[0])
print(f"{d.split(chr(47))[-1]:14s} passes={passes//39} tot={tot/1000:7.1f} gateup={gu/1000:7.1f} down4={dn4/1000:6.1f} down6={dn6/1000:6.1f} red={red/1000:6.1f} swi={swi/1000:5.1f}")
for k,v in sorted(agg.items(),key=lambda kv:-kv[1][1])[:6]:
    if "mul_mat_q" in k[0] or "reduction" in k[0]:
        print(f"      {v[1]/1000:7.1f}ms n={v[0]:5d} gx={k[1]:6s} {k[0]}")
