"""Pure request/response contract for native System 1; no HTTP or model loading."""
import base64,json,math
MODEL='autotrust/JEV-27B-VL'
PROTOCOL='jev27-bare-v1'

def choice_payload(state,question,options,image_png=None):
    if not isinstance(question,str) or not question.strip():raise ValueError('A nonempty question is required')
    if not isinstance(options,list) or not 2<=len(options)<=256:raise ValueError('Native choice needs 2..256 options')
    if any(not isinstance(x,str) or not x.strip() for x in options) or len(set(options))!=len(options):raise ValueError('Unique nonempty string options required')
    if not isinstance(state,(str,dict,list)):raise ValueError('Official state accepts text, object, or multimodal list')
    if image_png is not None:
        if not isinstance(image_png,bytes) or not image_png.startswith(b'\x89PNG\r\n\x1a\n'):raise ValueError('Actual PNG bytes required')
        text=state if isinstance(state,str) else json.dumps(state,ensure_ascii=False,allow_nan=False)
        state=[text,{'image':'data:image/png;base64,'+base64.b64encode(image_png).decode()}]
    value={'kind':'choice','state':state,'question':question,'options':options,'thinking':'off','strategy':'single'}
    json.dumps(value,allow_nan=False)
    return value

def validate_choice(response,payload):
    if response.get('model')!=MODEL or response.get('protocol')!=PROTOCOL:raise ValueError('Wrong model/protocol')
    if response.get('kind')!='choice' or response.get('effective_kind')!='choice':raise ValueError('Wrong decision kind')
    options=payload['options']
    if response.get('options')!=options:raise ValueError('Option order changed')
    p=response.get('probabilities')
    if not isinstance(p,list) or len(p)!=len(options):raise ValueError('Probability shape mismatch')
    if any(type(x) not in (float,int) or not math.isfinite(x) or not 0<=x<=1 for x in p):raise ValueError('Finite probabilities required')
    if abs(sum(p)-1)>1e-5:raise ValueError('Probabilities must sum to one')
    i=response.get('choice_index')
    if type(i) is not int or i!=max(range(len(p)),key=p.__getitem__) or response.get('choice')!=options[i]:raise ValueError('Choice disagrees with probability argmax')
    if response.get('thinking',{}).get('used'):raise ValueError('Unexpected System 2 reasoning')
    if len(options)<=16 and response.get('adaptation')!='native':raise ValueError('Native <=16 option readout required')
    elapsed=response.get('elapsed_seconds')
    if type(elapsed) not in (float,int) or not math.isfinite(elapsed) or elapsed<0:raise ValueError('Finite elapsed time required')
    requests=response.get('num_model_requests')
    if type(requests) is not int or requests<1:raise ValueError('Actual native inference receipt required')
    usage=response.get('usage',{})
    for name in ('prompt_tokens','completion_tokens'):
        if type(usage.get(name)) is not int or usage[name]<0:raise ValueError('Token usage receipt missing')
    return {'choice_index':i,'choice':options[i],'probabilities':p,'usage':usage,'model_requests':requests,'model_wall_seconds':elapsed}
