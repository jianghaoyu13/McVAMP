# PSI R1 COS URDF

这份文档记录 PSI R1 机器人描述的 COS 版本。用途是只拿到一个
URDF URL 时，也能通过 URDF 内部的 HTTPS mesh 链接加载完整模型。

## 文件与链接

本地新增文件：

```text
robot_description/psi_r1/urdf/Psi_R1.cos.urdf
```

远端 URDF：

```text
https://psi-user-data-1351596430.cos.ap-shanghai.myqcloud.com/share_link/robot_description/psi_r1/urdf/Psi_R1.cos.urdf
```

远端资源前缀：

```text
cos://psi/share_link/robot_description/psi_r1/
https://psi-user-data-1351596430.cos.ap-shanghai.myqcloud.com/share_link/robot_description/psi_r1/
```

当前上传内容：

```text
meshes/              88 个 OBJ mesh
urdf/Psi_R1.urdf     原始 package:// 版本备份
urdf/Psi_R1.cos.urdf HTTPS mesh 链接版本
```

## 生成规则

生成 COS 版本时不改变标准文件；`Psi_R1.cos.urdf` 只替换 mesh 引用：

```text
package://psi_r1/meshes/<name>.obj
```

替换为：

```text
https://psi-user-data-1351596430.cos.ap-shanghai.myqcloud.com/share_link/robot_description/psi_r1/meshes/<name>.obj
```

## 重新上传

本地标准和 COS 文件已同步双手安装修正（两个手部固定关节均为
`rpy="0 0 0"`）；远端文件需要执行下面的上传步骤后才会包含该修正。

```bash
base=robot_description/psi_r1
remote=cos://psi/share_link/robot_description/psi_r1

coscli cp "$base/meshes/" "$remote/meshes/" -r --skip-dir --routines 8
coscli cp "$base/urdf/Psi_R1.urdf" "$remote/urdf/Psi_R1.urdf"
coscli cp "$base/urdf/Psi_R1.cos.urdf" "$remote/urdf/Psi_R1.cos.urdf"
```

## 验证

```bash
rg 'package://' "$base/urdf/Psi_R1.cos.urdf"
xmllint --noout "$base/urdf/Psi_R1.cos.urdf"
coscli ls "$remote/meshes/"
curl -I 'https://psi-user-data-1351596430.cos.ap-shanghai.myqcloud.com/share_link/robot_description/psi_r1/urdf/Psi_R1.cos.urdf'
```

期望结果：

- `Psi_R1.cos.urdf` 中没有 `package://`
- URDF 内有 88 个 HTTPS mesh URL
- 远端 `meshes/` 下有 88 个 OBJ
- URDF URL 和 mesh URL 均可直接 HTTP 访问
