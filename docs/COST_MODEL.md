# Spotlight Fund — 운영비 모델 (Operating cost model)

작성: 2026-12-18, 갱신: 2026-12-20 (현재 파일 gzip 실측 기준).

## 실측 페이지 무게 (2026-12-20 현재 파일)

GitHub Pages에서 내려받는 파일만 집계. ONNX Runtime WASM은 jsDelivr CDN에서 로드되어 호스팅 대역폭에 포함되지 않음.

| 파일 | 원본 | gzip 전송량 |
|---|---|---|
| index.html | 17,941 B | 6,255 B |
| app.js | 68,730 B | 22,461 B |
| styles.css | 12,086 B | 3,484 B |
| model_meta.json | 30,201 B | 7,369 B |
| model.onnx.b64.part01~06 | 5,104,901 B | 754,207 B |
| **합계 (첫 방문)** | **5,233,859 B** | **793,776 B = 0.794 MB ≈ 0.79 MB** |

- 추론은 100% 브라우저 내 실행(ONNX Runtime Web)이라 서버 추론 비용 $0.
- 재방문 시 브라우저 캐시로 모델 재다운로드가 없어 전송량은 위 수치보다 적음(상한으로 사용).

## 월 활성 사용자(MAU)별 대역폭과 비용

GitHub Pages 무료 한도: 월 100 GB 소프트 한도, 사이트 1 GB
(출처: https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits).

| MAU | 첫 방문 기준 월 전송량 | 무료 한도 사용률 | 월 운영비 |
|---|---|---|---|
| 1,000 | 0.79 GB | 0.8% | **$0** |
| 10,000 | 7.94 GB | 7.9% | **$0** |
| 100,000 | 79.4 GB | 79.4% | **$0** (한도 내) |

- **월 활성 1,000명당 운영비 $0** (추론·호스팅·DB 모두 없음).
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

> Spotlight Fund runs at effectively zero marginal cost. The entire system is a static site (0.794 MB, ≈0.79 MB, gzipped on first visit, measured on the current files) with the adoption-speed model executing 100% in the visitor's browser via ONNX Runtime Web — there is no inference server, database, or paid API. At 1,000 monthly active users this is ~0.79 GB of bandwidth, under 1% of GitHub Pages' free 100 GB/month allowance, so operating cost is **$0 per 1,000 monthly active users**; even 100,000 MAU stays within the free tier. Because costs do not scale with usage, essentially every ringgit donated (minus payment processing fees) reaches the shelter: under a conservative assumption of 1% donor conversion at RM10 average, 1,000 MAU yields RM100/month at ~100% margin.
