# Spotlight Fund — 운영비 모델 (Operating cost model)

작성: 2026-12-18, 갱신: 2026-12-20 (현재 파일 gzip 실측 기준).

## 실측 페이지 무게 (2026-12-20 현재 파일)

GitHub Pages에서 내려받는 파일만 집계. ONNX Runtime WASM은 jsDelivr CDN에서 로드되어 호스팅 대역폭에 포함되지 않으며, 따라서 사용자의 첫 방문 총 다운로드량은 아래 합계보다 큼(WASM은 첫 방문 후 캐시됨).

| 파일 | 원본 | gzip 전송량 |
|---|---|---|
| index.html | 19,291 B | 6,745 B |
| app.js | 72,304 B | 23,659 B |
| styles.css | 12,086 B | 3,484 B |
| model_meta.json | 30,201 B | 7,369 B |
| model.onnx.b64.part01~06 | 5,104,901 B | 754,207 B |
| **합계 (첫 방문)** | **5,238,783 B** | **795,464 B = 0.795 MB ≈ 0.80 MB** |

- 추론은 100% 브라우저 내 실행(ONNX Runtime Web)이라 서버 추론 비용 $0.
- 재방문 시 브라우저 캐시로 모델 재다운로드가 없어 전송량은 위 수치보다 적음(상한으로 사용).

## 월 활성 사용자(MAU)별 대역폭과 비용

GitHub Pages 무료 한도: 월 100 GB 소프트 한도, 사이트 1 GB
(출처: https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits).

| MAU | 첫 방문 기준 월 전송량 | 무료 한도 사용률 | 월 운영비 |
|---|---|---|---|
| 1,000 | 0.80 GB | 0.8% | **$0** |
| 10,000 | 7.95 GB | 8.0% | **$0** |
| 100,000 | 79.5 GB | 79.5% | **$0** (한도 내) |

- **월 활성 1,000명당 정적 운영비 $0** (추론·호스팅·DB 없음). 단, 운영 단계의 응원 서버 검증·검증된 QR 서빙·실시간 모금액 표시는 소규모 백엔드가 필요하며 파일럿 규모 기준 월 약 US$5로 별도 예산을 잡고 위 $0 수치에서 제외함. 스폰서 매치금은 플랫폼이 보관하지 않고 스폰서가 보호소에 직접 지급하는 설계.
- 대역폭 표는 MAU 1명당 월 1회 첫 방문을 가정한 상한임(재방문은 캐시로 더 적음). 후원 전환 가정도 방문자가 아닌 MAU 기준임.
- 한도를 넘는 규모에서는 Cloudflare Pages 등 정적 호스팅으로 이전해도 구조 변경 없이 $0 유지 가능(추측이 아닌 정적 파일 이전).
- 주의: GitHub Pages 약관상 상거래·온라인 비즈니스 용도 제한이 있어, 실결제를 붙이는 운영 단계에서는 Cloudflare Pages 등 정적 호스팅으로 이전할 계획. 현재 데모는 샌드박스 결제라 해당 없음.

## 예상 모금액 민감도 (가정 명시 — 실측 아님)

월 활성 1,000명 기준, 후원 전환율 × 평균 후원액(RM) 시나리오. 운영비가 $0이므로 전액이 보호소 몫(결제 수수료 제외).

| 전환율 | RM5 | RM10 | RM20 |
|---|---|---|---|
| 0.5% | RM25 | RM50 | RM100 |
| 1% | RM50 | RM100 | RM200 |
| 2% | RM100 | RM200 | RM400 |
| 5% | RM250 | RM500 | RM1,000 |

- 보수 시나리오(1% × RM10)에서도 월 RM100, 운영비 $0이라 마진율 ~100%(결제 수수료 차감 전).
- 전환율은 가정이므로 위 표 형태로 투명하게 제시함.

## 영문 요약 (English summary)

> Spotlight Fund's diagnosis and card generation run at effectively zero marginal cost: a static site (GitHub-hosted first-visit files 0.795 MB gzipped; the ONNX Runtime WASM is CDN-served and cached after first visit, so a first visit downloads more in total) with the model executing 100% in the visitor's browser — no inference server or paid API. Assuming one first visit per MAU per month (an upper bound; repeat visits are cached), 1,000 MAU is ~0.80 GB of GitHub-hosted bandwidth, under 1% of GitHub Pages' free 100 GB/month, so static operating cost is **$0 per 1,000 MAU**; even 100,000 MAU stays within the free tier. Production cheer verification, verified-QR serving and live totals need a small backend budgeted at roughly US$5/month at pilot scale, excluded from the $0 figures; a cheer-match sponsor would pay the shelter directly, so the platform holds no pool. Under a stated assumption of 1% of MAU donating RM10, 1,000 MAU yields RM100/month before payment fees.
