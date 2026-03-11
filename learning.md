# LiteLLM 源码学习笔记

## 一、项目概览

LiteLLM 是一个统一的 LLM 调用接口，支持 100+ 家 LLM 提供商（OpenAI、Anthropic、Bedrock、Azure、Vertex AI、Groq 等），以 OpenAI 兼容格式对外暴露。

### 两种使用方式

1. **Python SDK** — 在代码中直接调用 `litellm.completion()`，一行代码切换不同提供商
2. **AI Gateway（Proxy Server）** — 独立的 FastAPI 服务，提供统一的 REST API 网关

### 核心能力

| 能力 | 说明 |
|------|------|
| LLM 调用 | `/chat/completions`、`/responses`、`/embeddings`、`/images`、`/audio`、`/batches`、`/rerank` 等端点 |
| Agent 协议 | 支持 A2A 协议，可接入 LangGraph、Vertex AI Agent、Bedrock AgentCore 等 |
| MCP 工具 | 将 MCP Server 桥接到任意 LLM，支持 Cursor IDE 集成 |
| 路由/负载均衡 | Router 系统支持重试、fallback、多部署负载均衡 |
| 认证/授权 | 虚拟 API Key、JWT、OAuth2 |
| 可观测性 | 集成 Lunary、MLflow、Langfuse 等 |
| 护栏 | 安全和内容过滤 |

### 项目架构

- `litellm/main.py` — 核心入口，`completion()` 函数
- `litellm/llms/` — 各提供商的实现（每个一个子目录）
- `litellm/router.py` — 路由和负载均衡
- `litellm/proxy/` — FastAPI Proxy Server（网关）
- `litellm/types/` — Pydantic 类型定义
- `litellm/caching/` — 多后端缓存（Redis、内存、S3 等）
- `litellm/integrations/` — 第三方集成

### 技术栈

- Python，Poetry 管理依赖
- FastAPI（Proxy）、Prisma ORM（PostgreSQL/SQLite）
- Black + Ruff + MyPy 代码质量
- Next.js UI Dashboard
- 性能：8ms P95 延迟，1k RPS

---

## 二、模型 Token 判活机制

LiteLLM 的模型判活（验证 LLM API Key/Token 是否有效、端点是否可达）**并非通过专门的 token 校验 API，而是通过向模型发送一个真实的轻量级请求来实现的**。核心思路：**能成功完成一次调用 = 活的；调用失败 = 不健康**。

### 2.1 整体架构

```
配置 (config.yaml)
    |
    v
Proxy Server (proxy_server.py)
    |
    v
_run_background_health_check()   <-- 后台定时循环（while True + sleep）
    |
    v
perform_health_check()            <-- /health 端点也调用此函数
(proxy/health_check.py)
    |
    v
_run_model_health_check()         <-- 对每个 model 并发执行
    |
    v
litellm.ahealth_check()           <-- 核心判活函数
(litellm/main.py:7046)
    |
    v
根据 mode 分发到具体调用
(chat -> acompletion, embedding -> aembedding, ...)
```

### 2.2 触发方式

**方式一：后台定时检查（推荐）**

在 `config.yaml` 中开启：

```yaml
general_settings:
  background_health_checks: True
  health_check_interval: 300  # 默认 300 秒
  health_check_concurrency: 10  # 可选，并发数限制
```

`proxy_server.py:2100` 的 `_run_background_health_check()` 启动一个 `while True` 循环，每隔 `health_check_interval` 秒对所有模型做一次健康检查，结果缓存在全局变量 `health_check_results` 中。

**方式二：按需检查**

用户调用 `GET /health` 端点时，如果没有开启后台检查，会实时执行 `perform_health_check()`。

### 2.3 核心判活逻辑

关键函数 `litellm/main.py:7046` 的 `ahealth_check()`，根据模型的 `mode` 发送最小化的真实请求：

| 模式 (mode) | 调用方法 | 请求内容 |
|---|---|---|
| `chat` | `litellm.acompletion()` | `messages=[{"role":"user","content":"Hey how's it going?"}]`, `max_tokens=1` |
| `embedding` | `litellm.aembedding()` | `input=["test"]` |
| `audio_speech` | `litellm.aspeech()` | `input="test"`, `voice="alloy"` |
| `image_generation` | `litellm.aimage_generation()` | `prompt="test from litellm"` |
| `rerank` | `litellm.arerank()` | `query=""`, `documents=["my sample text"]` |
| `batch` | `litellm.alist_batches()` | 列出 batches（部分 provider 回退到 acompletion） |
| `responses` | `litellm.aresponses()` | `input="test"` |
| `ocr` | `litellm.aocr()` | 最小 PDF 文件 |

关键优化点（`health_check.py:225`）：

- **`max_tokens=1`** — 尽量减少 token 消耗和延迟
- **`cache: {"no-cache": True}`** — 不使用缓存，确保真实探活
- **超时控制** — 默认 60 秒 (`HEALTH_CHECK_TIMEOUT_SECONDS`)，可按模型单独设置 `health_check_timeout`

### 2.4 判活结果判定

```python
# health_check.py:208-221
for is_healthy, model in zip(results, model_list):
    if isinstance(is_healthy, dict) and "error" not in is_healthy:
        healthy_endpoints.append(...)    # 健康
    elif isinstance(is_healthy, dict):
        unhealthy_endpoints.append(...)  # 返回了 error
    else:
        unhealthy_endpoints.append(...)  # 异常
```

- 请求成功返回 -> 健康，同时提取响应头中的 rate limit 信息：
  - `x-ratelimit-remaining-requests`
  - `x-ratelimit-remaining-tokens`
  - `x-ms-region`（Azure 特有）
- 请求返回 error 或抛异常 -> 不健康

### 2.5 通配符模型的特殊处理

对于 `model: "*"` 的通配符路由（`health_check_helpers.py:18`）：

- 从该 provider 的已知模型中选出最便宜的 3 个
- 用第一个发请求，后两个作为 fallback
- 任一成功即视为该 provider 健康

### 2.6 多 Pod 共享健康检查

当配置了 Redis 且 `use_shared_health_check: True` 时，使用 `SharedHealthCheckManager` 在多个 Proxy Pod 之间共享健康检查结果，避免每个 Pod 重复探活。

### 2.7 结果持久化

健康检查结果会异步写入数据库（`_schedule_background_health_check_db_save`），支持通过 `/health/history` 端点查询历史记录。

### 2.8 总结

判活本质上是一个 **"发最小真实请求"的探针模式**，而不是调用某个专门的 "validate token" API。好处是：

1. **覆盖全链路** — 不仅验证 token，还验证网络连通性、端点可用性、quota 等
2. **通用性强** — 不依赖各 provider 是否提供 token 校验 API
3. **附带 rate limit 信息** — 顺便获取剩余配额

缺点是每次健康检查会消耗少量 token（`max_tokens=1`），但这是可接受的代价。

---

## 三、Token 耗尽时的容错机制（保证用户不断）

LiteLLM 通过 Router 的**多层容错机制**来保证用户在 Token 耗尽时不中断服务。

### 3.1 整体容错流程

```
用户A请求
    |
    v
Router: get_available_deployment()
  从健康的 deployment 中选一个（过滤掉已冷却的）
    |
    v
调用 Deployment-1 (API Key A)
    |
    v  429/额度耗尽
    |
    v
[1] 冷却 (Cooldown): 将 Deployment-1 标记为冷却，暂时隔离
    |
    v
[2] 重试 (Retry): 从同组剩余健康 deployment 中重新选
    -> 选到 Deployment-2 (API Key B) -> 成功！
    |
    v  如果同组也全挂了
    |
[3] 回退 (Fallback): 切换到完全不同的模型组
    gpt-4o -> claude-sonnet -> deepseek
    -> 成功！
```

### 3.2 方案一：同模型多 Key 部署（最常用）

在 `config.yaml` 中为同一个模型配置多个 deployment，每个用不同的 API Key：

```yaml
model_list:
  - model_name: gpt-4o           # 统一对外名称
    litellm_params:
      model: openai/gpt-4o
      api_key: sk-key-A           # Key A
    model_info:
      id: deployment-1

  - model_name: gpt-4o           # 同名！Router 视为同一组
    litellm_params:
      model: openai/gpt-4o
      api_key: sk-key-B           # Key B（备用）
    model_info:
      id: deployment-2

  - model_name: gpt-4o
    litellm_params:
      model: openai/gpt-4o
      api_key: sk-key-C           # Key C（备用）
    model_info:
      id: deployment-3
```

当 Key A 耗尽返回 429 时，Router 的处理逻辑（`router.py:5349`）：

1. **Cooldown 机制** — 将 Deployment-1 放入冷却缓存（默认 1 秒 TTL）
2. **立即重试** — 发现同组还有健康的 Deployment-2/3，0 秒延迟立即重试
3. **选择新 Deployment** — 通过路由策略选到 Deployment-2，用 Key B 发请求
4. **对用户透明** — 用户完全感知不到切换

冷却触发条件（`router_utils/cooldown_handlers.py:166-258`）：

- **429 RateLimitError** -> 必定触发冷却（多 deployment 时）
- **错误率超过 67%** 且请求 >= 5 次 -> 触发冷却
- **100% 失败率** 且有足够流量 -> 触发冷却
- **401/404 认证错误** -> 必定触发冷却

### 3.3 方案二：Fallback 到不同模型

当同组所有 Key 都耗尽时，可配置 fallback 到其他模型组：

```yaml
router_settings:
  num_retries: 3
  fallbacks:
    - gpt-4o: [claude-sonnet, deepseek-chat]   # 指定 fallback 链
    - "*": [gpt-4o-mini]                        # 通配：任何模型失败都可 fallback

  # 也可以按错误类型配置不同 fallback
  context_window_fallbacks:
    - gpt-4o: [gpt-4o-mini]     # 上下文超长时 fallback
```

Fallback 执行逻辑（`router.py:5058-5247`）：

```
主模型重试全部失败
    |
    v
查找 fallback 映射：gpt-4o -> [claude-sonnet, deepseek-chat]
    |
    v
尝试 claude-sonnet（会递归进入 retry 逻辑）
    |  如果也失败
    v
尝试 deepseek-chat
    |
    v
最大 fallback 深度：5 层（可配 max_fallbacks）
```

### 3.4 方案三：预调用检查（Pre-call RPM/TPM Check）

在请求发出之前就检查额度是否足够，避免浪费一次失败调用：

```yaml
router_settings:
  routing_strategy: usage-based-routing-v2
  enable_pre_call_checks: true   # 启用预调用检查
```

路由策略 `lowest_tpm_rpm_v2.py` 会在选择 deployment 时：

- 检查该 deployment 的 RPM/TPM 是否已经接近上限
- 如果接近上限，直接跳过选下一个
- 根据已用量加权选择最空闲的 deployment

### 3.5 方案四：自定义重试策略

针对不同错误类型设置不同的重试次数：

```yaml
router_settings:
  retry_policy:
    RateLimitErrorRetries: 5        # 429 多试几次
    AuthenticationErrorRetries: 0   # 401 不试了
    TimeoutErrorRetries: 3
    InternalServerErrorRetries: 2

  # 甚至可以按模型组单独设
  model_group_retry_policy:
    gpt-4o:
      RateLimitErrorRetries: 10
```

### 3.6 冷却系统参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `cooldown_time` | 1 秒 | 部署进入冷却的时长 |
| 冷却触发条件 | 429 状态码 | RateLimitError 必定触发（多 deployment 时） |
| 失败率阈值 | 67% | 错误率超过 67% 且请求 >= 5 次时触发 |
| 冷却存储 | 内存/Redis | 多 Pod 时用 Redis 共享冷却状态 |
| 恢复机制 | TTL 自动过期 | 冷却时间到后自动回到健康池 |

### 3.7 重试错误判定逻辑

`should_retry_this_error()`（`router.py:5598-5670`）判定哪些错误可以重试：

- **不重试**: `ContextWindowExceededError`、`ContentPolicyViolationError`、`NotFoundError`(404)、400 Bad Request
- **重试**: `RateLimitError`（有健康 deployment 或 fallback 时）、所有 5xx 错误、Timeout、401/403（多 deployment 时）

### 3.8 推荐配置

```yaml
model_list:
  # 同模型多 Key，确保不断
  - model_name: gpt-4o
    litellm_params: { model: openai/gpt-4o, api_key: sk-key-A }
  - model_name: gpt-4o
    litellm_params: { model: openai/gpt-4o, api_key: sk-key-B }
  - model_name: gpt-4o
    litellm_params: { model: openai/gpt-4o, api_key: sk-key-C }

router_settings:
  routing_strategy: usage-based-routing-v2  # 按用量均衡分配
  enable_pre_call_checks: true              # 预检查额度
  num_retries: 3                            # 同组重试 3 次
  cooldown_time: 1                          # 冷却 1 秒
  fallbacks:
    - gpt-4o: [claude-sonnet, deepseek-chat]  # 全挂了换模型

general_settings:
  background_health_checks: true
  health_check_interval: 60
```

---

## 四、用户请求绑定同一 Deployment（Deployment Affinity）

LiteLLM 实现了用户请求绑定同一 Token/Deployment 的能力，提供了 **四种粒度的亲和性绑定**，核心实现在 `DeploymentAffinityCheck` 类（`router_utils/pre_call_checks/deployment_affinity_check.py`）。

### 4.1 四种亲和性模式（优先级从高到低）

| 亲和性类型 | 配置关键字 | 绑定键 | 存储方式 | 优先级 |
|-----------|-----------|--------|---------|-------|
| Encrypted Content | `encrypted_content_affinity` | item ID / content 内编码 | 无需缓存 | 最高 |
| Responses API | `responses_api_deployment_check` | `previous_response_id` 内编码 | 无需缓存 | 高 |
| Session ID | `session_affinity` | `metadata.session_id` | DualCache, TTL | 中 |
| API Key | `deployment_affinity` | `sha256(virtual_key)` | DualCache (内存/Redis), TTL | 低 |

### 4.2 API Key 亲和性（`deployment_affinity`）

**场景**：同一个用户（Virtual Key）的所有请求路由到同一个后端 Deployment。

**配置方式**：

```yaml
router_settings:
  optional_pre_call_checks:
    - deployment_affinity
  deployment_affinity_ttl_seconds: 3600  # 绑定有效期，默认 1 小时
```

**工作流程**：

```
用户A第1次请求（Key = sk-user-a）
    |
    v
Router: 无缓存命中 -> 正常路由策略选中 Deployment-2
    |
    v
Pre-call hook: 写入缓存
    Key:   deployment_affinity:v1:{model_group}:{sha256(sk-user-a)}
    Value: { model_id: "deployment-2" }
    TTL:   3600s
    |
    v
用户A第2次请求（Key = sk-user-a）
    |
    v
async_filter_deployments(): 缓存命中！
    -> 从 healthy_deployments 中过滤出只有 Deployment-2
    -> 返回 [Deployment-2]
    |
    v
Router: 只看到一个候选 -> 直接选 Deployment-2（同一个！）
```

关键细节：

- 绑定键是 `user_api_key_hash`（Proxy 的 Virtual Key 哈希），**不是** OpenAI 的 `user` 参数
- 缓存存储在 `DualCache`（内存 + 可选 Redis），多 Pod 可共享
- 如果绑定的 deployment 进入冷却（不健康），**会自动退回正常路由**，不会死等

### 4.3 Session ID 亲和性（`session_affinity`）

**场景**：同一个会话中的请求绑定同一 deployment（比如多次对话共享上下文缓存）。

```yaml
router_settings:
  optional_pre_call_checks:
    - session_affinity
```

用户在 metadata 中传入 `session_id`：

```python
response = litellm.completion(
    model="gpt-4o",
    messages=[...],
    metadata={"session_id": "conv-12345"}
)
```

缓存键格式：`deployment_affinity:v1:session:{model_group}:{session_id}`

### 4.4 Responses API 亲和性（`responses_api_deployment_check`）

**场景**：Responses API 的 `previous_response_id` 必须路由到原来的 deployment。

```yaml
router_settings:
  optional_pre_call_checks:
    - responses_api_deployment_check
```

LiteLLM 在返回 response_id 时，会把 `model_id` 编码进 response_id 本身，下次请求带着 `previous_response_id` 来时直接解码出目标 deployment，**无需缓存查找**。

### 4.5 Encrypted Content 亲和性（`encrypted_content_affinity`）

**场景**：Codex 等模型返回 `encrypted_content`，该内容和特定 API Key 的 org 绑定，必须回到同一 deployment。

```yaml
router_settings:
  optional_pre_call_checks:
    - encrypted_content_affinity
```

model_id 编码在 encrypted item ID 或 content 中，也是无缓存、自描述的方式。

实现在 `router_utils/pre_call_checks/encrypted_content_affinity_check.py`。

### 4.6 亲和性 vs 容错的关系

```
用户A请求 -> Affinity 过滤 -> 只剩绑定的 Deployment-2
                                    |
                              +-----+-----+
                              | 健康？     |
                              +-----+-----+
                           Yes |         | No（冷却中）
                               |         |
                        用 Deployment-2   放弃亲和性，退回全量
                        （保持绑定）      healthy_deployments
                                          （选其他的，不会断）
```

**亲和性是"尽力而为"（best-effort）的**：

- 绑定的 deployment 健康 -> 走它
- 绑定的 deployment 不健康（比如 Token 耗尽、冷却中）-> **自动放开**，走正常路由
- TTL 到期 -> 下次重新绑定（可能选到不同 deployment）

### 4.7 关键源码位置

| 文件 | 作用 |
|------|------|
| `litellm/router.py:1211-1257` | Router 中接入 DeploymentAffinityCheck 的初始化逻辑 |
| `litellm/router_utils/pre_call_checks/deployment_affinity_check.py` | 统一亲和性实现（API Key + Session ID + Responses API） |
| `litellm/router_utils/pre_call_checks/encrypted_content_affinity_check.py` | Encrypted Content 亲和性实现 |
| `litellm/router_utils/pre_call_checks/responses_api_deployment_check.py` | Responses API 亲和性（已废弃，合并到 DeploymentAffinityCheck） |

---

## 五、关键源码文件索引

| 模块 | 核心文件 | 说明 |
|------|---------|------|
| 入口 | `litellm/main.py` | `completion()`, `ahealth_check()` |
| 路由 | `litellm/router.py` | Router 类，重试/fallback/部署选择 |
| 冷却 | `litellm/router_utils/cooldown_handlers.py` | 冷却决策逻辑 |
| 冷却缓存 | `litellm/router_utils/cooldown_cache.py` | 冷却存储（Redis/内存）、TTL |
| Fallback | `litellm/router_utils/fallback_event_handlers.py` | Fallback 循环编排 |
| 路由策略 | `litellm/router_strategy/lowest_tpm_rpm_v2.py` | 基于用量的路由，预调用 RPM/TPM 检查 |
| 健康检查（Proxy） | `litellm/proxy/health_check.py` | `perform_health_check()`，并发检查编排 |
| 健康检查（Core） | `litellm/litellm_core_utils/health_check_helpers.py` | 按 mode 分发的 handler，通配符模型处理 |
| 健康检查端点 | `litellm/proxy/health_endpoints/_health_endpoints.py` | `/health`, `/health/readiness`, `/health/liveliness` |
| 后台健康检查 | `litellm/proxy/proxy_server.py:2100` | `_run_background_health_check()` 定时循环 |
| 亲和性 | `litellm/router_utils/pre_call_checks/deployment_affinity_check.py` | 部署亲和性绑定 |
| 常量 | `litellm/constants.py` | 默认超时、间隔等配置 |
| 类型 | `litellm/types/router.py` | `RetryPolicy`, `RouterRateLimitError` 等 |

---

## 六、请求如何分发给不同 Provider

LiteLLM 的核心价值在于：用户以统一的 OpenAI 格式发请求，LiteLLM 自动将其转换为各 Provider 的原生格式。这套机制基于**策略模式**，通过 `model` 前缀识别 Provider，查找对应的 Config 类，执行参数映射和请求转换。

### 6.1 整体调用链

```
用户调用 litellm.completion(model="anthropic/claude-sonnet-4-20250514", messages=[...])
    |
    v
[1] get_llm_provider()                      -- 解析 Provider
    model="anthropic/claude-sonnet-4-20250514"
    -> provider="anthropic", model="claude-sonnet-4-20250514"
    |
    v
[2] get_optional_params()                    -- 参数映射
    OpenAI 格式参数 -> Provider 原生参数
    例: max_tokens -> max_tokens (Anthropic 保持)
        stop -> stop_sequences (Anthropic 重命名)
        response_format -> tool (Anthropic 翻译为工具调用)
    |
    v
[3] completion() 大 if/elif 分发              -- 路由到 Provider 处理分支
    custom_llm_provider == "anthropic" -> 进入 Anthropic 分支
    |
    v
[4] BaseLLMHTTPHandler.completion()          -- 统一 HTTP 调用框架
    |
    +-> provider_config.validate_environment()  -- 校验 API Key、构造 Headers
    +-> provider_config.get_complete_url()      -- 构造请求 URL
    +-> provider_config.transform_request()     -- 转换请求体（核心！）
    +-> provider_config.sign_request()          -- 签名（如 Bedrock AWS SigV4）
    +-> httpx POST 发送请求
    +-> provider_config.transform_response()    -- 转换响应为 OpenAI 格式
    |
    v
返回统一的 ModelResponse（OpenAI 格式）
```

### 6.2 第一步：Provider 识别（get_llm_provider）

文件：`litellm/litellm_core_utils/get_llm_provider_logic.py:99`

LiteLLM 通过 model 字符串中的**前缀**来识别 Provider：

```python
# 用户传入                          # 解析结果
"openai/gpt-4o"                   -> provider="openai",      model="gpt-4o"
"anthropic/claude-sonnet-4-20250514" -> provider="anthropic",  model="claude-sonnet-4-20250514"
"azure/my-deployment"             -> provider="azure",       model="my-deployment"
"bedrock/us-west-2/anthropic..."  -> provider="bedrock",     model="anthropic..."
"groq/llama-3.1-70b"             -> provider="groq",        model="llama-3.1-70b"
```

识别顺序：

1. 如果传了 `custom_llm_provider` 参数，直接使用
2. 检查 model 前缀是否在 `litellm.provider_list` 中
3. 检查 `api_base` 是否匹配已知的 OpenAI 兼容端点（如 `api.groq.com`）
4. 检查 JSON 注册的自定义 Provider（`JSONProviderRegistry`）
5. 回退到 `litellm.model_cost` 字典中查找模型名

### 6.3 第二步：参数映射（get_optional_params）

文件：`litellm/utils.py:3846`

用户传的是 OpenAI 格式的参数，需要转换为各 Provider 的原生参数。分三步：

**Step 1：检查参数支持性**

每个 Provider Config 实现 `get_supported_openai_params()` 方法，声明自己支持哪些 OpenAI 参数：

```python
# AnthropicConfig.get_supported_openai_params()
["stream", "stop", "temperature", "top_p", "max_tokens", "max_completion_tokens",
 "tools", "tool_choice", "response_format", "thinking", "reasoning_effort", ...]
```

不支持的参数：
- 如果 `drop_params=True` -> 静默丢弃
- 否则 -> 抛出 `UnsupportedParamsError`

**Step 2：参数名/值转换**

每个 Provider Config 实现 `map_openai_params()` 方法，做具体的参数名和参数值映射：

```python
# AnthropicConfig.map_openai_params() 示例
"max_tokens"          -> "max_tokens"           # 保持不变
"max_completion_tokens" -> "max_tokens"          # 重命名
"stop"                -> "stop_sequences"        # 重命名
"response_format"     -> "output_format" 或 tool  # 翻译为 Anthropic 原生结构
"tools"               -> Anthropic 格式的 tools    # 结构转换
"tool_choice"         -> AnthropicMessagesToolChoice  # 类型转换
```

**Step 3：额外参数注入**

Provider Config 的 `get_config()` 方法提供默认配置（如 Anthropic 必须有 `max_tokens` 默认值）。

### 6.4 第三步：请求分发（completion 大 if/elif）

文件：`litellm/main.py:1620-3100+`

`completion()` 函数内有一个巨大的 if/elif 分支，根据 `custom_llm_provider` 把请求路由到不同的处理逻辑：

```python
if custom_llm_provider == "azure":
    # Azure 特有逻辑：api_version, deployment_id, AD token ...
    response = azure_chat_completions.completion(...)

elif custom_llm_provider == "anthropic":
    # Anthropic: 走 BaseLLMHTTPHandler
    response = base_llm_http_handler.completion(...)

elif custom_llm_provider == "bedrock":
    # Bedrock: AWS 签名、region 处理
    response = base_llm_http_handler.completion(...)

elif (custom_llm_provider == "openai"
      or custom_llm_provider == "deepinfra"
      or custom_llm_provider == "groq"
      or custom_llm_provider == "together_ai"
      or custom_llm_provider in litellm.openai_compatible_providers
      ...):
    # OpenAI 兼容类：共用同一套逻辑，只是 api_base/api_key 不同
    response = openai_chat_completions.completion(...)
```

大多数 Provider 最终都走 `BaseLLMHTTPHandler.completion()`，差异全部封装在各自的 Config 类中。

### 6.5 第四步：Provider Config —— 策略模式的核心

每个 Provider 都有一个继承自 `BaseConfig` 的配置类，实现了 4 个核心抽象方法：

```
BaseConfig (litellm/llms/base_llm/chat/transformation.py)
    |
    +-- get_supported_openai_params()  -- 声明支持哪些 OpenAI 参数
    +-- map_openai_params()            -- OpenAI 参数 -> Provider 原生参数
    +-- validate_environment()         -- 校验 API Key，构造 HTTP Headers
    +-- transform_request()            -- 构造 Provider 原生请求体
    +-- transform_response()           -- Provider 响应 -> OpenAI 格式 ModelResponse
    +-- get_complete_url()             -- 构造完整请求 URL
    +-- sign_request()                 -- 请求签名（如 AWS SigV4）
    +-- get_error_class()              -- 错误映射
```

**Config 类注册**在 `ProviderConfigManager`（`litellm/utils.py:7859`）中，是一个 Provider -> Config 的字典映射：

```python
_PROVIDER_CONFIG_MAP = {
    LlmProviders.OPENAI:     lambda: litellm.OpenAIGPTConfig(),
    LlmProviders.ANTHROPIC:  lambda: litellm.AnthropicConfig(),
    LlmProviders.AZURE:      lambda model: _get_azure_config(model),
    LlmProviders.BEDROCK:    lambda model: _get_bedrock_config(model),
    LlmProviders.GROQ:       lambda: litellm.GroqChatConfig(),
    LlmProviders.DEEPSEEK:   lambda: litellm.DeepSeekChatConfig(),
    LlmProviders.GEMINI:     lambda: litellm.GoogleAIStudioGeminiConfig(),
    # ... 80+ 个 Provider
}
```

### 6.6 第五步：统一 HTTP 处理（BaseLLMHTTPHandler）

文件：`litellm/llms/custom_httpx/llm_http_handler.py:155`

大多数 Provider 共享同一个 HTTP 处理框架，流程固定：

```python
class BaseLLMHTTPHandler:
    def completion(self, model, messages, ...):
        # 1. 获取 Provider Config
        provider_config = ProviderConfigManager.get_provider_chat_config(
            model=model, provider=custom_llm_provider
        )

        # 2. 校验环境 & 构造 Headers
        headers = provider_config.validate_environment(
            api_key=api_key, headers=headers, model=model, ...
        )

        # 3. 构造完整 URL
        api_base = provider_config.get_complete_url(
            api_base=api_base, model=model, ...
        )

        # 4. 转换请求体（核心转换！）
        data = provider_config.transform_request(
            model=model, messages=messages,
            optional_params=optional_params, ...
        )

        # 5. 签名（Bedrock 等需要 AWS SigV4）
        headers, signed_body = provider_config.sign_request(
            headers=headers, request_data=data, api_base=api_base, ...
        )

        # 6. 发送 HTTP 请求
        response = httpx_client.post(url=api_base, headers=headers, data=data)

        # 7. 转换响应为 OpenAI 格式
        return provider_config.transform_response(
            model=model, raw_response=response, model_response=model_response, ...
        )
```

### 6.7 具体示例：同一请求到不同 Provider 的转换

用户请求：
```python
litellm.completion(
    model="xxx/yyy",
    messages=[{"role": "user", "content": "Hello"}],
    max_tokens=100,
    temperature=0.7,
    stop=["END"]
)
```

| 环节 | OpenAI | Anthropic | Bedrock (Claude) |
|------|--------|-----------|-----------------|
| URL | `https://api.openai.com/v1/chat/completions` | `https://api.anthropic.com/v1/messages` | `https://bedrock-runtime.us-west-2.amazonaws.com/model/.../invoke` |
| Headers | `Authorization: Bearer sk-...` | `x-api-key: sk-ant-...`, `anthropic-version: 2023-06-01` | AWS SigV4 签名 |
| 请求体 model | `"model": "gpt-4o"` | `"model": "claude-sonnet-4-20250514"` | 不在 body 中，在 URL path 中 |
| 请求体 messages | `"messages": [{"role":"user","content":"Hello"}]` | `"messages": [{"role":"user","content":"Hello"}]` | `"messages": [{"role":"user","content":"Hello"}]` |
| 请求体 max_tokens | `"max_tokens": 100` | `"max_tokens": 100` | `"max_tokens": 100` |
| 请求体 stop | `"stop": ["END"]` | `"stop_sequences": ["END"]` | `"stop_sequences": ["END"]` |
| 签名 | 无 | 无 | AWS SigV4（headers + signed body） |
| 响应转换 | 几乎无需转换（原生 OpenAI） | `content[0].text` -> `choices[0].message.content` | 同 Anthropic，加上 region-based 定价 |

### 6.8 OpenAI 兼容类 Provider 的简化处理

很多 Provider（Groq、DeepSeek、Together AI、Fireworks、Cerebras 等）的 API 完全兼容 OpenAI 格式，它们共享同一套逻辑，只需要修改：

- `api_base`（不同的 URL）
- `api_key`（不同的环境变量名）
- 少量参数的增删

这类 Provider 在 `completion()` 中被合并到同一个 elif 分支：

```python
elif (custom_llm_provider == "openai"
      or custom_llm_provider == "deepinfra"
      or custom_llm_provider == "groq"
      or custom_llm_provider == "together_ai"
      or custom_llm_provider in litellm.openai_compatible_providers
      or JSONProviderRegistry.exists(custom_llm_provider)):
    # 共用 OpenAI 的请求逻辑，只改 api_base 和 api_key
```

### 6.9 Provider 目录结构

每个 Provider 在 `litellm/llms/` 下有独立子目录，典型结构：

```
litellm/llms/anthropic/
    chat/
        transformation.py       # AnthropicConfig：参数映射 + 请求/响应转换
        handler.py              # （如有）特殊调用逻辑
    common_utils.py             # 通用工具函数
    cost_calculator.py          # 成本计算
```

当前有 80+ 个 Provider 子目录。

### 6.10 自定义 Provider 扩展

LiteLLM 支持通过 JSON 配置注册新的 OpenAI 兼容 Provider（`JSONProviderRegistry`），无需写代码：

```yaml
# 在 config.yaml 中注册
model_list:
  - model_name: my-model
    litellm_params:
      model: my_provider/model-name
      api_base: https://my-provider.com/v1
      api_key: os.environ/MY_PROVIDER_KEY
```

对于非 OpenAI 兼容的 Provider，则需要创建新的 Config 子类实现 `transform_request()` / `transform_response()` 等方法。

### 6.11 关键源码位置

| 文件 | 作用 |
|------|------|
| `litellm/litellm_core_utils/get_llm_provider_logic.py` | Provider 识别逻辑 |
| `litellm/utils.py:3846 get_optional_params()` | 参数映射入口，分发到各 Config 的 `map_openai_params()` |
| `litellm/utils.py:7859 ProviderConfigManager` | Provider -> Config 注册表 |
| `litellm/main.py:1620-3100+` | `completion()` 大 if/elif 分发 |
| `litellm/llms/base_llm/chat/transformation.py` | `BaseConfig` 抽象基类，定义 4 个核心抽象方法 |
| `litellm/llms/custom_httpx/llm_http_handler.py:155` | `BaseLLMHTTPHandler`，统一 HTTP 调用框架 |
| `litellm/llms/{provider}/chat/transformation.py` | 各 Provider 的具体转换实现 |

---

## 七、自定义 Header 透传机制

LiteLLM 支持多种方式向 Provider 发送自定义 Header。

### 7.1 传递 Header 的方式

| 方式 | 适用场景 | 作用域 |
|------|---------|--------|
| `extra_headers={...}` 参数 | SDK 直接调用 | 单次请求 |
| config.yaml `extra_headers` | Proxy 部署配置 | 该 deployment 的所有请求 |
| 客户端 HTTP Header 透传 | Proxy 客户端 -> Provider | 单次请求，自动匹配规则 |
| `extra_body={...}` 参数 | 注入额外请求体字段 | 单次请求 |
| `litellm.headers = {...}` | 全局默认 Header | 所有请求 |

### 7.2 SDK 调用时传 extra_headers

```python
litellm.completion(
    model="anthropic/claude-sonnet-4-20250514",
    messages=[{"role": "user", "content": "Hello"}],
    extra_headers={
        "X-My-Custom-Header": "my-value",
        "anthropic-beta": "some-feature",
    },
)
```

流转路径（`main.py`）：

```
extra_headers 参数
    |
    v
headers = kwargs.get("headers") or extra_headers    # main.py:1222
headers.update(extra_headers)                        # main.py:1235-1236
    |
    v
optional_params["extra_headers"] = extra_headers     # 注入到各 Provider 分支
    |
    v
BaseLLMHTTPHandler.completion()
    -> provider_config.validate_environment(headers=headers, ...)
    -> headers = {**headers, **provider_headers}       # 合并
    -> httpx.post(url=..., headers=headers, ...)       # 最终发送
```

### 7.3 Proxy config.yaml 中配置（部署级别）

```yaml
model_list:
  - model_name: my-claude
    litellm_params:
      model: anthropic/claude-sonnet-4-20250514
      api_key: sk-ant-xxx
      extra_headers:
        X-Custom-Tenant: "tenant-123"
        anthropic-beta: "some-feature"
```

`litellm_params` 的 Pydantic 模型设置了 `extra="allow"`，因此接受任意字段。

### 7.4 Proxy 自动透传规则

当客户端通过 HTTP 请求 Proxy 时，Proxy 会自动识别并透传部分 Header。

核心函数：`_get_forwardable_headers()`（`litellm/proxy/litellm_pre_call_utils.py:374`）

**透传规则：**

| Header 模式 | 行为 | 原因 |
|-------------|------|------|
| `x-*`（除 `x-stainless-*`） | 透传 | 通用自定义 Header |
| `x-stainless-*` | 过滤掉 | SDK 元数据，会导致 OpenAI SDK 报错 |
| `anthropic-beta` | 透传 | Anthropic beta 功能控制 |
| `user-agent` | 透传（本地修改后） | 客户端标识 |
| `authorization` (含 `sk-sp-*`) | 特殊处理 | Anthropic OAuth Token 自动识别 |
| 其他（如 `accept`, `content-type`） | 不透传 | 由 LiteLLM/httpx 自行设置 |

**Provider 特定 Header 的处理：**

`add_provider_specific_headers_to_request()`（`litellm_pre_call_utils.py:1924`）会：

- 识别 `anthropic-version`、`anthropic-beta` 等已知 Provider Header
- 包装为 `ProviderSpecificHeader`，只在匹配的 Provider 上附加
- 不会把 Anthropic 的 Header 错误地发给 OpenAI

### 7.5 实战：转发 Claude Code CLI 请求

Claude Code CLI 发送的 Header 分析：

| Header | LiteLLM 处理 | 需要手动配置？ |
|--------|-------------|-------------|
| `authorization: Bearer sk-sp-...` | 自动识别 OAuth Token | 不需要 |
| `anthropic-version: 2023-06-01` | Provider 自动添加 | 不需要 |
| `anthropic-beta: claude-code-20250219,...` | Proxy 自动透传 | 不需要 |
| `anthropic-dangerous-direct-browser-access` | 检测到 `sk-sp-*` 时自动添加 | 不需要 |
| `x-app: cli` | 自动透传（`x-` 前缀） | 不需要 |
| `user-agent: claude-cli/2.1.69` | 自动透传（本地修改后） | 不需要 |
| `x-stainless-*` | 故意过滤 | 不需要（也不应该传） |
| `content-type: application/json` | httpx 自动设置 | 不需要 |

配置示例：

```yaml
model_list:
  - model_name: claude-sonnet
    litellm_params:
      model: anthropic/claude-sonnet-4-20250514
      api_key: os.environ/ANTHROPIC_API_KEY

general_settings:
  master_key: sk-litellm-master-key
```

Proxy 处理流程：

```
Claude Code CLI 请求
  Header: authorization: Bearer sk-sp-a97ad85...
  Header: anthropic-beta: claude-code-20250219,...
  Header: x-app: cli
  Header: user-agent: claude-cli/2.1.69 (external, cli)
    |
    v
LiteLLM Proxy
    |
    +-> _get_forwardable_headers():
    |     x-app: cli              -> 透传
    |     anthropic-beta: ...     -> 透传
    |     user-agent: ...         -> 透传
    |     x-stainless-*           -> 过滤
    |
    +-> add_provider_specific_headers_to_request():
    |     anthropic-version       -> ProviderSpecificHeader
    |     anthropic-beta          -> ProviderSpecificHeader
    |
    +-> AnthropicConfig.validate_environment():
    |     检测到 sk-sp-*（OAuth token）
    |     自动添加: anthropic-dangerous-direct-browser-access: true
    |     自动添加: anthropic-version: 2023-06-01
    |     自动合并: anthropic-beta headers
    |
    v
最终发给 Anthropic API 的 Headers:
  authorization: Bearer sk-sp-...
  anthropic-version: 2023-06-01
  anthropic-beta: claude-code-20250219,...
  anthropic-dangerous-direct-browser-access: true
  x-app: cli
  user-agent: claude-cli/2.1.69 (external, cli)
  content-type: application/json
```

### 7.6 本地修改：user-agent 透传

原始代码中 `_get_forwardable_headers()` 不透传 `user-agent`，只将其存入 metadata 用于日志。

修改文件：`litellm/proxy/litellm_pre_call_utils.py:373-395`

```python
# 新增 2 行
elif header.lower() == "user-agent":
    forwarded_headers[header] = value
```

测试文件：`tests/proxy_unit_tests/test_proxy_server.py::test_add_headers_to_request`
- 在测试 headers 中新增 `user-agent`
- 在断言中验证 `user-agent` 出现在 forwarded_headers 中

### 7.7 关键源码位置

| 文件 | 作用 |
|------|------|
| `litellm/proxy/litellm_pre_call_utils.py:374` | `_get_forwardable_headers()` — Header 透传过滤规则 |
| `litellm/proxy/litellm_pre_call_utils.py:1924` | `add_provider_specific_headers_to_request()` — Provider 专属 Header 处理 |
| `litellm/litellm_core_utils/get_provider_specific_headers.py` | `ProviderSpecificHeaderUtils` — 按 Provider 匹配分发 Header |
| `litellm/types/utils.py:3315` | `ProviderSpecificHeader` TypedDict 定义 |
| `litellm/types/llms/anthropic.py:609` | `ANTHROPIC_API_HEADERS` — Anthropic 专用 Header 白名单 |
| `litellm/llms/anthropic/common_utils.py:467` | `validate_environment()` — Anthropic 自动 Header（OAuth、beta 等） |
| `litellm/main.py:1222-1236` | `completion()` 中 headers/extra_headers 合并逻辑 |
