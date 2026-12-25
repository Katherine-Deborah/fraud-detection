"""Server-side latency of a running gateway, from the `latency_ms` field it
returns (excludes the client-to-container network path). Closed loop: N
threads each send back-to-back requests to 127.0.0.1:8090.

    .venv-serving/Scripts/python serving/measure_server_latency.py
"""
import requests, time, random, threading, statistics as st, sys
accts=[f"acct_{i:06d}" for i in range(0,50000,7)]
cats=["electronics"]  # the numbers in docs/serving.md used this single category; swap in data_generation MERCHANT_CATEGORIES for a mix
def q(v,p): v=sorted(v); return v[min(len(v)-1,int(len(v)*p))]
def run(threads, seconds):
    srv=[]; cli=[]; lock=threading.Lock(); stop=time.time()+seconds
    def w():
        s=requests.Session()
        while time.time()<stop:
            a=time.perf_counter()
            r=s.post("http://127.0.0.1:8090/predict",json={"account_id":random.choice(accts),"amount":round(random.uniform(5,800),2),"merchant_category":random.choice(cats)})
            c=(time.perf_counter()-a)*1000
            if r.status_code==200:
                with lock: srv.append(r.json()["latency_ms"]); cli.append(c)
    ts=[threading.Thread(target=w) for _ in range(threads)]; [t.start() for t in ts]; [t.join() for t in ts]
    print(f"threads={threads:3} n={len(srv):6} rps={len(srv)/seconds:5.0f} | server-side latency_ms p50={q(srv,.5):6.1f} p95={q(srv,.95):6.1f} p99={q(srv,.99):6.1f} | client-measured p50={q(cli,.5):6.1f} p99={q(cli,.99):6.1f}")
run(1,15); 
for n in (1,5,50,100): run(n,30)
