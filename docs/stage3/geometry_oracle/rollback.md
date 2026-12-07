# Oracle 实验回退

本轮独立新增两个离线脚本、一个测试文件、一套文档与两个独立运行目录。正式加载入口、冻结配置、权重和既有候选源码没有改动。删除本轮文件前可按 [变更清单](change_manifest.json) 核对路径。

仅回退本轮时，在仓库根目录删除以下清单中的文件和目录。文件夹路径在脚本中检查了预期的仓库路径前缀及链接属性。该操作会移除本轮诊断和运行记录，保留先前的 Stage 3 文档、交付包、回传 JSON、数据集和已存在的 benchmark 改动。

```powershell
$oracleRoot = (Resolve-Path -LiteralPath '.').Path
$oracleFiles = @(
    'scripts/stage3/oracle_contours.py',
    'scripts/stage3/evaluate_geometry_oracle.py',
    'tests/improvements/test_oracle_contours.py'
)
$oracleDirs = @(
    'docs/stage3/geometry_oracle',
    'results/stage3/geometry_oracle/20261130-224428-1c3ef98f',
    'outputs/stage3_geometry_oracle_reference/baseline3-20261130-223436-844944'
)
$oraclePaths = @{}
foreach ($oracleRelative in ($oracleFiles + $oracleDirs)) {
    $oracleExpected = [IO.Path]::GetFullPath((Join-Path $oracleRoot $oracleRelative))
    $oracleItem = Get-Item -LiteralPath $oracleExpected -ErrorAction Stop
    if ($oracleItem.FullName -ne $oracleExpected -or
        !$oracleExpected.StartsWith($oracleRoot + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw "Unexpected rollback target $oracleExpected"
    }
    for ($oracleParent = [IO.DirectoryInfo]::new($oracleExpected);
         $null -ne $oracleParent -and $oracleParent.FullName -ne $oracleRoot;
         $oracleParent = $oracleParent.Parent) {
        $oracleEntry = Get-Item -LiteralPath $oracleParent.FullName -ErrorAction Stop
        if ($oracleEntry.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            throw "Linked rollback target $($oracleEntry.FullName)"
        }
    }
    $oraclePaths[$oracleRelative] = $oracleExpected
}
foreach ($oracleRelative in $oracleFiles) {
    Remove-Item -LiteralPath $oraclePaths[$oracleRelative]
}
foreach ($oracleRelative in $oracleDirs) {
    Remove-Item -LiteralPath $oraclePaths[$oracleRelative] -Recurse
}
```

空的父目录可保留。使用 Git 交付后，如需撤销已提交版本，先查看实际提交范围，按上述路径回退并单独审查差异。
