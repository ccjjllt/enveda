"""Add missing C41 structures in the last five positions, then order the retained PC candidates."""
from protected_tail import last_five_new


def expanded_consensus(stock, pc_ranked, identify):
    keys=[identify(s) for s in stock]
    if None in keys or len(set(keys))!=len(keys):
        return list(stock)
    old_ranks={key:i for i,key in enumerate(keys,1)}
    pc={}
    for i,s in sorted(pc_ranked.items()):
        key=identify(s)
        if key is not None:
            pc.setdefault(key,(i,s))
    expanded=last_five_new(keys,pc)
    retained=[key for key in expanded if key in pc]
    def priority(key):
        pos=old_ranks.get(key)
        agreement=3/(2+pc[key][0])+(3/(2+pos) if pos is not None else 0.)
        return -agreement,old_ranks.get(key,99),pc[key][0]
    queue=iter(sorted(retained,key=priority))
    original=dict(zip(keys,stock,strict=True))
    output=[]
    for key in expanded:
        if key in pc:
            chosen=next(queue)
            output.append(original.get(chosen,pc[chosen][1]))
        else:
            output.append(original[key])
    if {identify(s) for s in output}!=set(expanded) or len(output)!=len(stock):
        raise ValueError('Rank fusion altered the expanded roster')
    return output
