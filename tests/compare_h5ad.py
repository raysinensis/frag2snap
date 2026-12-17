import sys, hdf5plugin, h5py, numpy as np
a, b = h5py.File(sys.argv[1]), h5py.File(sys.argv[2])
bad = []
def attrs(o):
    out = {}
    for k in o.attrs:
        t = o.attrs.get_id(k).get_type(); v = o.attrs[k]
        out[k] = (type(t).__name__, getattr(t, "get_sign", lambda: None)(), np.asarray(v).tolist())
    return out
def walk(name, oa):
    if name not in b: bad.append(f"missing in ours: {name}"); return
    ob = b[name]
    if type(oa) != type(ob): bad.append(f"type differs: {name}"); return
    if attrs(oa) != attrs(ob): bad.append(f"attrs differ: {name}\n   ref={attrs(oa)}\n   our={attrs(ob)}")
    if isinstance(oa, h5py.Dataset):
        if oa.dtype != ob.dtype: bad.append(f"dtype {name}: {oa.dtype} vs {ob.dtype}")
        if oa.maxshape != ob.maxshape: bad.append(f"maxshape {name}: {oa.maxshape} vs {ob.maxshape}")
        x, y = oa[...], ob[...]
        if x.dtype.kind in "fc": ok = x.shape == y.shape and np.allclose(x, y, rtol=0, atol=1e-12)
        else: ok = x.shape == y.shape and np.array_equal(x, y)
        if not ok: bad.append(f"values differ: {name}")
a.visititems(walk)
def extra(name, _):
    if name not in a: bad.append(f"extra in ours: {name}")
b.visititems(extra)
if attrs(a) != attrs(b): bad.append("root attrs differ")
print("IDENTICAL (structure, attrs, dtypes, values)" if not bad else "\n".join(bad))
