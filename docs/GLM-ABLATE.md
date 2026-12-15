# Raw refusal directions for GLM-5.3-Flash

The `maya` engine accepts alesha-pro’s raw float32 files. Set these variables
before starting the engine, or put the same names and values in the config’s
`env` section. In PowerShell, replace the example path with your file.

```powershell
$env:STRATA_GLM_ABLATE = 'D:\vectors\glm53-refusal-per-block-3dir.layers45.f32'
$env:STRATA_GLM_ABLATE_LAYERS = '45'
```

Look for one `glm ablate: 552960 values from ...` line ending in
`per layer, L=45, K=3, scale 1`. The file is 2,211,840 bytes.
An unreadable or malformed file produces an `ablation OFF` warning.
To turn it off, remove the path and restart. The equivalent `MAYA_` names
take precedence when both prefixes are set.

- **Per layer** uses a headerless `45 × K × 4096` array in layer order.
  Before each FFN write, Maya projects the FFN output and all four residual
  streams. A layer of zeros is skipped.
- **Block outputs** uses a `K × 4096` array with the layer count unset.
  Maya projects the token embedding and every mixer and FFN output.

For each supplied direction in order, Maya applies `x -= scale * dot(x, v) * v`.
`STRATA_GLM_ABLATE_SCALE` defaults to 1. Supply orthonormal directions.
The raw file applies to every request. The existing `--ablate` GGUF direction
is independent and applies in addition when enabled. Leave it off to use
only the raw file.
