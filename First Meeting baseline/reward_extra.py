"""Optional bounded numeric proximity reward, only for supplied training labels."""
from reward import parse_answer, INVALID

def shaped_reward(completions, answer, **kwargs):
    """Score exact answers, invalid completions and bounded numeric proximity."""
    scores=[]
    for completion, target in zip(completions, answer):
        text=completion[0]['content'] if isinstance(completion,list) else completion
        pred=parse_answer(text)
        target=int(target)
        if pred==INVALID: score=0.0
        elif pred==target: score=1.0
        else: score=0.1+0.2/(1+abs(pred-target)/max(1,abs(target)))
        scores.append(score)
    return scores

if __name__=='__main__':
    s=shaped_reward(['FINAL: 10','FINAL: 9','FINAL: 100','bad'],[10]*4)
    assert s[0]==1 and 0==s[3] and 0.1<s[2]<s[1]<0.3
    print('Shaped reward tests passed.')
