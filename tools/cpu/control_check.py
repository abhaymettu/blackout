import codec, controls

print(controls.contradiction(codec.o))
for i in range(20, 24):
    print(i, controls.baseline(codec.o, codec.tok, 123456, 128, 12, i), flush=True)
