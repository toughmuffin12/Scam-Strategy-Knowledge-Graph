from __future__ import annotations
import hashlib, json, pathlib
import numpy as np
class CachedSentenceEmbedder:
    def __init__(self, model_id, cache_path, batch_size=32, device='cpu'):
        from sentence_transformers import SentenceTransformer
        self.model_id=model_id; self.cache_path=pathlib.Path(cache_path); self.cache_path.parent.mkdir(parents=True,exist_ok=True)
        self.model=SentenceTransformer(model_id,device=device,local_files_only=True); self.batch_size=batch_size
        try:self.cache=json.loads(self.cache_path.read_text(encoding='utf-8'))
        except Exception:self.cache={}
    def __call__(self,texts):
        keys=[hashlib.sha256((self.model_id+'\0'+t).encode()).hexdigest() for t in texts]
        missing=list(dict.fromkeys(t for t,k in zip(texts,keys) if k not in self.cache))
        for i in range(0,len(missing),self.batch_size):
            chunk=missing[i:i+self.batch_size]; vec=self.model.encode(chunk,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False)
            for t,v in zip(chunk,vec):self.cache[hashlib.sha256((self.model_id+'\0'+t).encode()).hexdigest()]=v.astype('float32').tolist()
        self.cache_path.write_text(json.dumps(self.cache,separators=(',',':')),encoding='utf-8')
        return np.asarray([self.cache[k] for k in keys],dtype='float32')
    def stats(self):return {'model_id':self.model_id,'cached_texts':len(self.cache),'dimension':self.model.get_sentence_embedding_dimension(),'cache_path':str(self.cache_path)}
