# イシュー報告 & ライセンス

## イシュー報告

バグレポートや機能提案は [GitHub Issues](https://github.com/LemonDouble/hayakoe/issues) に登録してください。

## ライセンス

| 構成要素 | ライセンス |
|---|---|
| HayaKoe コード | AGPL-3.0（オリジナル Style-Bert-VITS2 準拠） |
| ユーザー辞書モジュール (user_dict) | LGPL-3.0（VOICEVOX ENGINE 由来） |
| JVNV 音声モデル | CC BY-SA 4.0 |
| DeBERTa | CC BY-SA 4.0 ([ku-nlp/deberta-v2-large-japanese-char-wwm](https://huggingface.co/ku-nlp/deberta-v2-large-japanese-char-wwm)) |
| 英語 → カタカナ辞書 (loanwords_gairaigo) | GPL-3.0 |

ライセンス全文はリポジトリルートの [LICENSE](https://github.com/LemonDouble/hayakoe/blob/main/LICENSE)・[LGPL_LICENSE](https://github.com/LemonDouble/hayakoe/blob/main/LGPL_LICENSE)・[GPL_LICENSE](https://github.com/LemonDouble/hayakoe/blob/main/GPL_LICENSE) にあります。

配布パッケージ（wheel）にも `hayakoe-*.dist-info/licenses/` として全文が同梱されます。
