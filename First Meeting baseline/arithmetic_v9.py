"""V9 scaled-adapter scratchpad training and prediction with equation-format rewards. Uses official training rows and the shared answer parser."""
import argparse, csv, json, time
from pathlib import Path
from reward import parse_answer, INVALID, arithmetic_reward
from experiment import load_base, CAP

ROOT = Path(__file__).resolve().parent
ATTN = ['q_proj','k_proj','v_proj','o_proj']
MLP = ['gate_proj','up_proj','down_proj']

PROMPT_VERSION = "v9_scaled_scratch_1"
SOURCE_VERSION = "v7_official_only_1"

def render_prompt(tok, expression):
    user = (
        f"Calculate {expression}. Start with the first operation and write one short numeric equation per line. "
        "For a two-digit product, split one factor into tens and ones and add the partial products. "
        "Use parentheses first, then multiplication, then addition or subtraction. "
        "Use no prose or LaTeX. End with one separate line FINAL: followed by the integer."
    )
    messages = [{'role': 'user', 'content': user}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + "First equation: "

def scale_source(model, meta):
    import torch
    from peft.tuners.lora.layer import LoraLayer

    if meta["prompt_version"] == SOURCE_VERSION:
        with torch.no_grad():
            for layer in model.modules():
                if isinstance(layer, LoraLayer):
                    layer.lora_B["default"].weight.mul_(0.35)

def format_reward(completions, answer, **kwargs):
    import re

    equation = r"[-+0-9()*×− =]+?=\s*([+-]?\d+)"
    scores = []
    for text, label in zip(completions, answer):
        target = int(label)
        pred = parse_answer(text)
        right_sides = []
        for line in text.splitlines():
            line = re.sub(r"^(?:[A-Za-z][A-Za-z ]*:\s*|[0-9]+[.)]\s*)", "", line.strip())
            match = re.fullmatch(equation, line)
            if match:
                right_sides.append(int(match.group(1)))
        if pred == target:
            scores.append(1.05 if right_sides else 1.0)
        elif pred == INVALID and right_sides and right_sides[-1] == target:
            scores.append(0.35)
        else:
            scores.append(0.0)
    return scores

def messages(expression, prompt):
    if prompt == 'direct':
        text = f'Calculate {expression}. Follow parentheses first, then multiplication, then addition and subtraction. Return only FINAL: followed by the integer answer.'
    elif prompt == 'work':
        text = f'Calculate {expression}. Use standard order of operations. Show brief working if helpful. End with a separate line FINAL: followed by the integer answer.'
    else:
        text = (f'Calculate {expression}. Use parentheses first, then multiplication, then addition and subtraction. '
                'Write short equations only. For a two-digit times two-digit multiplication, split into tens and ones and combine the partial products. '
                'Finish with a separate line FINAL: followed by the integer answer. No prose or LaTeX.')
    return [{'role':'user','content':text}]

def rows(path):
    with open(path, newline='') as f: return list(csv.DictReader(f))

def train_rows():
    import hashlib
    path=ROOT/'train.csv'
    if hashlib.sha256(path.read_bytes().replace(b'\r\n',b'\n')).hexdigest() != '80a6221d6aaf2a0bd342be18a59be27fa2eeb157b124aff22413c45286df10ee':
        raise ValueError('train.csv differs from the original supplied training data.')
    return rows(path)

def weighted_rows(focus):
    data = train_rows()
    if focus:
        data = data + [r for r in data if r['difficulty'] in ('medium', 'hard')] + [r for r in data if r['difficulty'] == 'hard']
    return data

def exact_reward(completions, answer, **kwargs):
    return [float(parse_answer(c[0]['content'] if isinstance(c, list) else c) == int(y))
            for c,y in zip(completions,answer)]

def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))

def check(model):
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert 0 < n <= CAP, n
    assert all('lora_' in k for k,p in model.named_parameters() if p.requires_grad)
    for p in model.parameters():
        if p.requires_grad: p.data = p.data.float()
    print('Trainable parameters:', n, flush=True)
    return n

def setup(a):
    from transformers import set_seed
    from peft import LoraConfig, get_peft_model, PeftModel
    set_seed(a.seed)
    import torch
    torch.set_float32_matmul_precision('high')
    model, tok, bf16 = load_base()
    if a.init:
        meta = json.loads((Path(a.init)/'v2_config.json').read_text())
        if meta.get('prompt_version') not in (SOURCE_VERSION, PROMPT_VERSION) or meta.get('official_only') is not True or meta['prompt'] != a.prompt:
            raise ValueError('Only matching V7 official-only adapters are accepted; never initialize from V6.')
        a.layout = meta['layout']
        model = PeftModel.from_pretrained(model, a.init, is_trainable=True)
        scale_source(model, meta)
    else:
        if a.layout == 'qv':
            cfg = dict(r=14,lora_alpha=28,target_modules=['q_proj','v_proj'])
        else:
            cfg = dict(r=1,lora_alpha=2,target_modules=ATTN+MLP,
                       rank_pattern={k:2 for k in MLP},alpha_pattern={k:4 for k in MLP})
        model = get_peft_model(model,LoraConfig(task_type='CAUSAL_LM',bias='none',lora_dropout=0.,**cfg))
    n=check(model)
    model.config.use_cache=True
    return model,tok,bf16,n

def save(a, trainer, tok, n, start):
    import torch
    out=Path(a.output); adapter=out/'adapter'
    trainer.save_model(str(adapter)); tok.save_pretrained(str(adapter))
    meta={'prompt_version':PROMPT_VERSION,'official_only':True,'prompt':a.prompt,'max_new_tokens':128,'mode':a.mode,'init':a.init,'layout':a.layout,'source_scale':0.35,'reward':'format','seed':a.seed,'trainable_parameters':n}
    write_json(adapter/'v2_config.json',meta)
    write_json(out/'stats.json',{**meta,'seconds':time.monotonic()-start,'gpu':torch.cuda.get_device_name(),'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'arguments':vars(a)})
    write_json(out/'history.json',trainer.state.log_history)

def sft(a):
    import torch
    from datasets import Dataset
    from transformers import Trainer, TrainingArguments
    model,tok,bf16,n=setup(a)
    tok.padding_side='right'
    examples=[]
    for row in weighted_rows(a.focus):
        prompt=messages(row['expression'],a.prompt)
        prefix=tok.apply_chat_template(prompt,tokenize=True,add_generation_prompt=True)
        full=tok.apply_chat_template(prompt+[{'role':'assistant', 'content':f"FINAL: {row['answer']}"}],tokenize=True,add_generation_prompt=False)
        assert full[:len(prefix)]==prefix, 'Chat template prefix mismatch'
        if len(full)-len(prefix)>128:
            raise ValueError("Training target exceeds 128 tokens")

        examples.append({'input_ids':full,'labels':[-100]*len(prefix)+full[len(prefix):]})
    if not examples: raise ValueError('No usable training examples')
    print('SFT training examples:',len(examples),flush=True)
    def collate(batch):
        width=max(len(x['input_ids']) for x in batch)
        return {k:torch.tensor(v,dtype=torch.long) for k,v in {
            'input_ids':[x['input_ids']+[tok.pad_token_id]*(width-len(x['input_ids'])) for x in batch],
            'attention_mask':[[1]*len(x['input_ids'])+[0]*(width-len(x['input_ids'])) for x in batch],
            'labels':[x['labels']+[-100]*(width-len(x['labels'])) for x in batch]}.items()}
    args=TrainingArguments(output_dir=a.output,num_train_epochs=a.epochs,per_device_train_batch_size=a.batch,gradient_accumulation_steps=a.accum,learning_rate=a.lr,warmup_ratio=.05,lr_scheduler_type='cosine',fp16=not bf16,bf16=bf16,gradient_checkpointing=a.checkpointing,gradient_checkpointing_kwargs={'use_reentrant':False},logging_steps=20,save_strategy='epoch',save_total_limit=2,report_to='none',seed=a.seed,remove_unused_columns=False,max_grad_norm=1.,save_only_model=False)
    trainer=Trainer(model=model,args=args,train_dataset=Dataset.from_list(examples),data_collator=collate)
    start=time.monotonic(); torch.cuda.reset_peak_memory_stats(); trainer.train(); save(a,trainer,tok,n,start)

def grpo(a):
    import torch
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    model,tok,bf16,n=setup(a)
    data=weighted_rows(a.focus)
    ds=Dataset.from_list([{'prompt':render_prompt(tok,r['expression']),'answer':int(r['answer'])} for r in data])
    cfg=GRPOConfig(output_dir=a.output,max_steps=a.steps,per_device_train_batch_size=2,gradient_accumulation_steps=a.group,num_generations=a.group,max_prompt_length=256,max_completion_length=128,learning_rate=a.lr,temperature=a.temperature,top_p=1.,top_k=None,beta=a.beta,loss_type='bnpo',scale_rewards=False,reward_weights=[1.0, 0.0],num_iterations=1,mask_truncated_completions=True,fp16=not bf16,bf16=bf16,gradient_checkpointing=a.checkpointing,gradient_checkpointing_kwargs={'use_reentrant':False},use_vllm=False,logging_steps=10,save_strategy='steps',save_steps=150,save_total_limit=2,report_to='none',remove_unused_columns=False,seed=a.seed)
    trainer=GRPOTrainer(model=model,args=cfg,processing_class=tok,reward_funcs=[format_reward, exact_reward],train_dataset=ds)
    start=time.monotonic(); torch.cuda.reset_peak_memory_stats(); trainer.train(); save(a,trainer,tok,n,start)

def predict(a):
    import torch
    from peft import PeftModel
    model,tok,_=load_base()
    if a.adapter:
        meta=json.loads((Path(a.adapter)/'v2_config.json').read_text())
        assert meta['prompt']==a.prompt and meta.get('prompt_version') in (SOURCE_VERSION, PROMPT_VERSION) and meta.get('official_only') is True, 'Use matching script and saved prompt'
        model=PeftModel.from_pretrained(model,a.adapter)
        scale_source(model, meta)
    if a.data == 'test.csv' and (not a.adapter or meta.get('mode') != 'grpo' or meta.get('prompt_version') != PROMPT_VERSION):
        raise ValueError('Test predictions require a V7 GRPO adapter.')
    model.eval(); model.config.use_cache=True
    model.generation_config.do_sample=False
    model.generation_config.temperature=None
    model.generation_config.top_p=None
    model.generation_config.top_k=None
    data=rows(ROOT/a.data); records=[]
    if a.limit_per_level:
        if a.data != 'validation.csv': raise ValueError('Quick diagnostic is validation only')
        data=[r for level in ('easy','medium','hard') for r in [x for x in data if x['difficulty']==level][:a.limit_per_level]]
    for i in range(0,len(data),a.batch):
        batch=data[i:i+a.batch]
        prompts=[render_prompt(tok,r['expression']) for r in batch]
        inputs=tok(prompts,padding=True,add_special_tokens=False,return_tensors='pt').to('cuda')
        with torch.inference_mode():
            ids=model.generate(**inputs,max_new_tokens=128,do_sample=False,pad_token_id=tok.pad_token_id,eos_token_id=tok.eos_token_id,repetition_penalty=1.0,use_cache=True)
        texts=tok.batch_decode(ids[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True)
        records.extend({'id':r['id'],'answer':parse_answer(t),'completion':t} for r,t in zip(batch,texts))
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['id','answer'],extrasaction='ignore'); w.writeheader(); w.writerows(records)
    out.with_suffix('.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
    if a.data in ('validation.csv','train.csv'):
        metrics={}
        for level in ['all','easy','medium','hard']:
            pairs=[(r,p) for r,p in zip(data,records) if level=='all' or r['difficulty']==level]
            metrics[level]=sum(p['answer']==int(r['answer']) for r,p in pairs)/len(pairs)
            print(f'{level}: {metrics[level]:.2%}',flush=True)
        write_json(out.with_suffix('.metrics.json'),metrics)
    print('Invalid:',sum(r['answer']==INVALID for r in records),flush=True)

def selfcheck():
    data=train_rows()
    assert len(data)==1800 and len({r['id'] for r in data})==1800
    assert all(r['id'].startswith('train_') and parse_answer('FINAL: '+r['answer'])==int(r['answer']) for r in data)
    assert len(weighted_rows(True))==3600
    assert exact_reward(['FINAL: 7','FINAL: 8','bad'],[7,7,7])==[1.,0.,0.]
    assert arithmetic_reward(['FINAL: 7','FINAL: 8','bad'],[7,7,7])==[1.,.1,0.]
    print('Official training rows, parser, rewards and weighting checked.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='mode',required=True); sub.add_parser('selfcheck')
    for mode in ['grpo']:
        t=sub.add_parser(mode); t.add_argument('--output',required=True); t.add_argument('--init'); t.add_argument('--checkpointing',action='store_true'); t.add_argument('--layout',choices=['mixed','qv'],default='mixed'); t.add_argument('--prompt',choices=['scratch'],default='scratch'); t.add_argument('--seed',type=int,default=42); t.add_argument('--lr',type=float,default=3e-4 if mode=='sft' else 2e-5); t.add_argument('--focus',action='store_true')
        if mode=='sft':
            t.add_argument('--epochs',type=float,default=5); t.add_argument('--batch',type=int,default=8); t.add_argument('--accum',type=int,default=2)
        else:
            t.add_argument('--steps',type=int,default=450); t.add_argument('--group',type=int,choices=[4,8,16],default=8); t.add_argument('--temperature',type=float,default=.8); t.add_argument('--beta',type=float,default=0.); t.add_argument('--reward',choices=['format'],default='format')
    t=sub.add_parser('predict'); t.add_argument('--adapter'); t.add_argument('--prompt',choices=['scratch'],default='scratch'); t.add_argument('--data',choices=['validation.csv','train.csv','test.csv'],default='validation.csv'); t.add_argument('--output',required=True); t.add_argument('--batch',type=int,default=8); t.add_argument('--limit-per-level',type=int,default=0)
    a=p.parse_args()
    if a.mode=='selfcheck': selfcheck()
    else:
        if a.mode in ('sft','grpo') and Path(a.output).exists(): raise ValueError('Choose a new output directory to preserve existing results.')
        {'sft':sft,'grpo':grpo,'predict':predict}[a.mode](a)
