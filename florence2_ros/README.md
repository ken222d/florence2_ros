# florence2_ros

Florence-2 を ROS 2 Humble から使うノード。

## セットアップ(初回のみ)

```bash
cd /root/florence2_ws
source /opt/ros/humble/setup.bash
source src/florence2_venv/bin/activate
python -m colcon build --symlink-install   # venv の python で colcon を実行する
```

venv (`src/florence2_venv`) は ROS 2 の system Python と競合しないよう分けてある。
`--system-site-packages` 付きなので rclpy / cv_bridge / system の torch(cu128) はそのまま使える。
numpy は ROS に合わせて `src/constraints.txt` で `<2` に固定している。

## 起動

```bash
source /opt/ros/humble/setup.bash
source /root/florence2_ws/install/setup.bash
ros2 launch florence2_ros florence2.launch.py image_topic:=/camera/image_raw
```

実行ファイルの shebang は venv の Python なので、起動時に venv を activate する必要はない。

## トピック

| トピック | 型 | 内容 |
|---|---|---|
| `image` (remap) | sensor_msgs/Image | 入力 |
| `~/result` | std_msgs/String | 結果の JSON |
| `~/detections` | vision_msgs/Detection2DArray | bbox を返すタスクのとき(score は常に 1.0) |
| `~/annotated_image` | sensor_msgs/Image | 結果の描画 |

## パラメータ

`config/florence2.yaml` を参照。`task` と `text_input` は実行中に変更できる:

```bash
ros2 param set /florence2_node task "<CAPTION_TO_PHRASE_GROUNDING>"
ros2 param set /florence2_node text_input "a green car"
```
