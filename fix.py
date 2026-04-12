import sys 
content = open('inference.py').read() 
old = 'step_res.raise_for_status()\n        state = step_res.json()' 
new = old + '\n        print(f"      [DEBUG] state keys: {list(state.keys())}")' 
open('inference.py','w').write(content.replace(old,new,1)) 
