import csv, json, sys, time, threading, traceback, os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import joblib

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from evaluate_robustness import BertScorer

DATA = ROOT/'artifacts/dsi_full'
model = BertScorer(DATA/'E4_s42/best_model')
baseline = joblib.load(ROOT/'artifacts/tfidf/model.joblib')
lock = threading.Lock()
faq = """银行卡预留手机号怎么修改？
如何开通自动还款？
怎样取消自动还款？
花呗的额度在哪里查询？
借呗还有多少可用额度？
忘记支付密码怎么办？
怎么解绑银行卡？
如何查询转账记录？
怎么修改登录密码？
花呗怎么提前还款？
支付宝如何实名认证？
如何查看银行卡余额？
怎样关闭花呗？
怎么开通借呗？
转账迟迟没到账怎么办？
怎么查询花呗账单？""".splitlines()

def table(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

stats = dict(
    runs=[r for r in table(DATA/'ablation_results.csv') if r['mode']=='single' and r['group'] in ('E0','E4','E6') and r['seed']=='42'],
    probes=[r for r in table(DATA/'probe_categories.csv') if r['model'] in ('E0_s42','E4_s42')],
    sizes=table(HERE/'data_size_results.csv'), device=model.device, count=len(faq))

def predict(a,b):
    start=time.perf_counter()
    targets=[b] if b else faq
    pairs=[{'sentence1':a,'sentence2':t} for t in targets]
    with lock:
        scores=model(pairs)
        if not b:
            return dict(items=[dict(text=targets[i],score=float(scores[i])) for i in scores.argsort()[::-1][:3]],threshold=model.threshold)
        vec=baseline['vectorizer'].transform([a,b])
        sim=float(vec[0].multiply(vec[1]).sum())
    return dict(score=float(scores[0]),threshold=model.threshold,sim=min(1,sim),
                cutoff=float(baseline['threshold']),ms=round(1000*(time.perf_counter()-start)))

class Handler(BaseHTTPRequestHandler):
    def send(self,obj,status=200,kind='application/json'):
        if not isinstance(obj,bytes):
            obj=json.dumps(obj,ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header('Content-Type',kind+'; charset=utf-8')
        self.send_header('Content-Length',str(len(obj)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.end_headers()
        self.wfile.write(obj)

    def do_GET(self):
        if self.path=='/api/stats':
            return self.send(stats)
        types={'/':'text/html','/app.js':'text/javascript','/style.css':'text/css','/art.svg':'image/svg+xml'}
        if self.path not in types:
            return self.send({},404)
        self.send((HERE/'static'/(self.path[1:] or 'index.html')).read_bytes(),kind=types[self.path])

    def do_POST(self):
        keys={'/api/match':['a','b'],'/api/faq':['a']}.get(self.path)
        if not keys or self.headers.get_content_type()!='application/json':
            return self.send({},400)
        try:
            size=int(self.headers.get('Content-Length',0))
            if not 0<size<=4096:
                raise ValueError
            data=json.loads(self.rfile.read(size))
            values=[data[k].strip() for k in keys]
            for v in values:
                v.encode()
                if not 1<=len(v)<=60:
                    raise ValueError
        except (ValueError,TypeError,KeyError,AttributeError):
            return self.send(dict(error='每个问题请填写 1 至 60 个字。'),400)
        try:
            result=predict(values[0],values[1] if len(keys)==2 else None)
        except Exception:
            traceback.print_exc()
            return self.send(dict(error='模型推理失败，请查看服务器日志。'),500)
        self.send(result)

if __name__=='__main__':
    print(stats['device'],len(stats['runs']),len(stats['probes']),predict('怎么还款','如何还款'))
    ThreadingHTTPServer(('127.0.0.1',8765),Handler).serve_forever()
