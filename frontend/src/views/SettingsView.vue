<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { Cpu, KeyRound, ShieldCheck, Trash2, SlidersHorizontal, Sun, Moon, Monitor } from 'lucide-vue-next'
import StudioDialog from '@/components/StudioDialog.vue'
import { useTelemetry } from '@/composables/useTelemetry'
import { useWorkspace } from '@/composables/useWorkspace'
import { useTheme } from '@/composables/useTheme'
import { api } from '@/services/api'
import type { AppSettings, SiteAuthStatus } from '@/types/api'

const ws = useWorkspace()
const { telemetry, refreshTelemetry } = useTelemetry()
const { themeMode, setTheme } = useTheme()

const sources = ref<SiteAuthStatus[]>([])
const settings = ref<AppSettings | null>(null)
const authModalSite = ref<string | null>(null)
const authType = ref<'cookies_txt' | 'browser'>('browser')
const browserName = ref('firefox')
const cookieText = ref('')
const authFeedback = ref<string | null>(null)
const testUrl = ref('')
const testResult = ref<string | null>(null)
const msg = ref<string | null>(null)

const loading = ref(true)
const error = ref('')
const pending = ref(false)
const confirmAction = ref<'cache' | 'auth'>()
const removeSite = ref('')
function closeAuth() {
  cookieText.value = ''
  authModalSite.value = null
  authFeedback.value = null
}

async function loadAll() {
  loading.value = true
  error.value = ''
  try {
    const [srcs, st] = await Promise.all([api.getSourcesStatus(), api.getSettings()])
    sources.value = srcs
    settings.value = st
  } catch {
    error.value = '無法讀取來源和設定，請檢查後端服務。'
  } finally {
    loading.value = false
  }
}

async function perform(action: () => Promise<void>) {
  if (pending.value) return
  pending.value = true
  error.value = ''
  msg.value = null
  try {
    await action()
  } catch {
    error.value = '操作失敗，請檢查連線後重試。'
  } finally {
    pending.value = false
  }
}
function confirmRemoval() {
  const action = confirmAction.value
  confirmAction.value = undefined
  perform(action === 'cache' ? clearCache : () => removeSiteAuth(removeSite.value))
}

onMounted(loadAll)

async function saveSettings() {
  if (!settings.value) return
  try {
    settings.value = await api.patchSettings(settings.value)
    ws.applyConfig({ ...settings.value })
  } catch {
    error.value = '無法儲存設定，請重新載入後確認。'
    return
  }
  msg.value = '設定已儲存'
  setTimeout(() => (msg.value = null), 2000)
}

async function clearCache() {
  const r = await api.clearCache()
  msg.value = `已清除 ${r.removed_files} 個特徵快取檔`
  await refreshTelemetry()
}

async function unloadModels() {
  await api.unloadModels()
  msg.value = '已釋放 GPU 模型顯存'
  await refreshTelemetry()
}

async function submitSiteAuth() {
  if (!authModalSite.value || pending.value) return
  pending.value = true
  authFeedback.value = null
  try {
    const res = await api.saveSiteAuth(authModalSite.value, {
      auth_type: authType.value,
      browser_name: authType.value === 'browser' ? browserName.value : undefined,
      secret_value: authType.value === 'cookies_txt' ? cookieText.value : undefined,
    })
    authFeedback.value = res.warning || '授權設定已透過 Windows DPAPI 加密儲存'
    cookieText.value = ''
    await loadAll()
  } catch (e: any) {
    authFeedback.value = e?.response?.data?.detail || '儲存失敗'
  } finally {
    pending.value = false
  }
}

async function removeSiteAuth(site: string) {
  await api.deleteSiteAuth(site)
  await loadAll()
}

async function runSiteTest() {
  if (!testUrl.value.trim()) return
  testResult.value = '測試中...'
  const site = testUrl.value.includes('bilibili') ? 'bilibili' : 'youtube'
  const r = await api.testSiteSource(site, testUrl.value.trim()).catch(() => null)
  if (!r) {
    testResult.value = '連線失敗，請重試。'
    return
  }
  testResult.value = r.ok ? `連線成功：${(r.metadata as any)?.title || 'OK'}` : `失敗：${r.error}`
}

function statusPillClass(st: string) {
  if (st === 'cookie_free_ready' || st === 'valid') return 'pill-success'
  if (st === 'expiring_soon') return 'pill-warning'
  if (st === 'expired' || st === 'auth_failed') return 'pill-danger'
  return 'pill-neutral'
}

function statusLabel(st: string) {
  const m: Record<string, string> = {
    cookie_free_ready: '免登入就緒',
    valid: '工作階段有效',
    expiring_soon: '即將過期',
    expired: '已過期',
    auth_failed: '授權失效',
    not_configured: '未設定',
  }
  return m[st] || st
}

function siteName(site: string) {
  return (
    (
      { youtube: 'YouTube', bilibili: 'Bilibili', local: '本機檔案', generic: '影片直連' } as Record<
        string,
        string
      >
    )[site] || site
  )
}

function openAuth(site: string) {
  authModalSite.value = site
  authFeedback.value = null
}

function requestRemoval(site: string) {
  removeSite.value = site
  confirmAction.value = 'auth'
}
</script>
<template>
  <div class="page">
    <header class="page-head">
      <div>
        <h1>來源與設定</h1>
        <p>管理外觀、比對預設值與網站授權。</p>
      </div>
      <span v-if="msg" role="status">{{ msg }}</span>
    </header>
    <div v-if="error" class="feedback" role="alert">
      {{ error }} <button class="btn btn-sm" @click="loadAll">重新載入</button>
    </div>
    <div class="settings-grid">
      <div>
        <section>
          <h2 class="inline"><SlidersHorizontal :size="19" />外觀與比對</h2>
          <div class="form-row">
            <span>介面主題</span>
            <div class="seg-control">
              <button :class="{ active: themeMode === 'light' }" @click="setTheme('light')">
                <Sun :size="15" />淺色
              </button>
              <button :class="{ active: themeMode === 'dark' }" @click="setTheme('dark')">
                <Moon :size="15" />深色
              </button>
              <button :class="{ active: themeMode === 'system' }" @click="setTheme('system')">
                <Monitor :size="15" />跟隨系統
              </button>
            </div>
          </div>
          <template v-if="settings">
            <label class="form-row"
              >預設網站下載解析度
              <select
                v-model="settings.resolution"
                class="select"
                :disabled="pending"
                @change="perform(saveSettings)"
              >
                <option value="360p">360p</option>
                <option value="480p">480p (建議)</option>
                <option value="720p">720p</option>
                <option value="1080p">1080p</option>
              </select>
            </label>
            <label class="form-row"
              >預設判定門檻 {{ settings.match_threshold }}%
              <input
                type="range"
                min="40"
                max="90"
                step="5"
                v-model.number="settings.match_threshold"
                :disabled="pending"
                @change="perform(saveSettings)"
              />
            </label>
            <label class="form-row"
              >無字幕時的語音辨識
              <select
                class="select"
                v-model="settings.whisper_model"
                :disabled="pending"
                @change="perform(saveSettings)"
              >
                <option value="small">Whisper small</option>
                <option value="medium">Whisper medium</option>
              </select>
            </label>
          </template>
        </section>
        <section>
          <h2 class="inline"><Cpu :size="19" />系統資源</h2>
          <p v-if="!telemetry" class="muted">等待後端服務連線…</p>
          <div v-if="telemetry" class="hw-box">
            <div class="hw-row">
              <span>GPU</span><span class="tabular">{{ telemetry.gpu_name || 'CPU 模式' }}</span>
            </div>
            <div class="hw-row">
              <span>VRAM 使用</span
              ><span class="tabular">{{ telemetry.vram_allocated_mb }} / {{ telemetry.vram_total_mb }} MB</span>
            </div>
            <div class="hw-row">
              <span>後端 RAM</span><span class="tabular">{{ telemetry.ram_process_mb }} MB</span>
            </div>
            <div class="hw-row">
              <span>已載入模型</span
              ><span class="tabular">{{ telemetry.loaded_models.join(', ') || '閒置' }}</span>
            </div>
            <div class="hw-row">
              <span>特徵快取空間</span><span class="tabular">{{ telemetry.cache_size_mb }} MB</span>
            </div>
          </div>

          <div class="hw-actions">
            <button class="btn btn-sm" :disabled="pending || ws.isRunning.value" @click="perform(unloadModels)">
              釋放模型顯存
            </button>
            <button
              class="btn btn-danger btn-sm"
              :disabled="pending || ws.isRunning.value"
              @click="confirmAction = 'cache'"
            >
              清除特徵快取
            </button>
          </div>
        </section>
      </div>
      <section>
        <h2 class="inline"><ShieldCheck :size="19" />影片來源</h2>
        <p class="muted">公開影片優先使用免登入方式。網站憑證以 Windows DPAPI 在本機加密保存。</p>
        <p v-if="loading" role="status">讀取來源中…</p>
        <div class="source-list">
          <div v-for="s in sources" :key="s.site" class="source-card">
            <div class="src-top">
              <strong>{{ siteName(s.site) }}</strong>
              <span class="pill" :class="statusPillClass(s.status)">
                {{ statusLabel(s.status) }}
                <template v-if="s.days_remaining != null"> ({{ s.days_remaining }} 天)</template>
              </span>
            </div>
            <p class="src-notes">{{ s.notes }}</p>
            <div v-if="s.last_error" class="src-err">{{ s.last_error }}</div>
            <div v-if="s.site !== 'local'" class="src-actions">
              <button
                class="btn btn-sm"
                @click="openAuth(s.site)"
              >
                <KeyRound :size="12" /> {{ s.configured ? '更新授權' : '設定授權' }}
              </button>
              <button
                v-if="s.configured"
                class="btn btn-ghost btn-sm"
                @click="requestRemoval(s.site)"
              >
                <Trash2 :size="12" /> 清除
              </button>
            </div>
          </div>
        </div>

        <div class="probe-tester inline">
          <input
            v-model="testUrl"
            class="input"
            placeholder="輸入影片網址測試連線"
            @keydown.enter="perform(runSiteTest)"
          />
          <button class="btn" :disabled="pending || !testUrl.trim()" @click="perform(runSiteTest)">
            測試解析
          </button>
        </div>
        <div v-if="testResult" class="feedback" role="status">{{ testResult }}</div>
      </section>
    </div>
    <StudioDialog
      v-if="authModalSite"
      :title="siteName(authModalSite) + ' 授權設定'"
      :busy="pending"
      @close="closeAuth"
    >
      <div class="auth-row">
        <label><input v-model="authType" type="radio" value="browser" /> 沿用本機瀏覽器登入狀態</label>
        <label><input v-model="authType" type="radio" value="cookies_txt" /> 匯入 cookies.txt（加密保存）</label>
      </div>
      <div v-if="authType === 'browser'" class="auth-field">
        <select v-model="browserName" class="select">
          <option value="firefox">Firefox（建議）</option>
          <option value="edge">Microsoft Edge</option>
          <option value="chrome">Google Chrome</option>
        </select>
      </div>
      <div v-else class="auth-field">
        <textarea v-model="cookieText" class="textarea" rows="3" placeholder="貼上 Netscape cookies.txt 內容..." />
      </div>
      <div class="auth-actions">
        <button
          class="btn btn-primary btn-sm"
          @click="submitSiteAuth"
          :disabled="pending || (authType === 'cookies_txt' && !cookieText.trim())"
        >
          加密儲存
        </button>
        <span v-if="authFeedback" class="feedback-txt">{{ authFeedback }}</span>
      </div>
    </StudioDialog>
    <StudioDialog
      v-if="confirmAction"
      :title="confirmAction === 'cache' ? '清除特徵快取？' : '清除 ' + siteName(removeSite) + ' 授權？'"
      @close="confirmAction = undefined"
    >
      <p>
        {{
          confirmAction === 'cache'
            ? '下次比對需要重新擷取特徵，既有結果不受影響。'
            : '需要登入的影片將無法使用這份授權。'
        }}
      </p>
      <div class="actions">
        <button class="btn" @click="confirmAction = undefined">取消</button>
        <button class="btn btn-danger" @click="confirmRemoval">確認清除</button>
      </div>
    </StudioDialog>
  </div>
</template>
<style scoped>
.settings-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: clamp(32px, 5vw, 90px);
}
.settings-grid > * {
  min-width: 0;
}
h2 {
  margin-bottom: 18px;
}
section + section {
  margin-top: var(--block-gap);
  padding-top: var(--block-gap);
  border-top: 1px solid var(--border-subtle);
}
.form-row,
.hw-row,
.src-top,
.hw-actions,
.src-actions,
.auth-row label,
.auth-actions {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
.form-row,
.src-top,
.hw-row {
  justify-content: space-between;
}
.form-row {
  padding-block: 10px;
}
.form-row .select,
.form-row input {
  width: min(100%, 220px);
}
.hw-row {
  padding-block: 7px;
  font-size: var(--small);
  color: var(--text-secondary);
}
.hw-row span:last-child {
  max-width: 72%;
  color: var(--text-primary);
  text-align: right;
  overflow-wrap: anywhere;
}
.hw-actions,
.probe-tester {
  margin-top: 18px;
}
.source-card {
  padding-block: 18px;
  border-bottom: 1px solid var(--border-subtle);
}
.src-notes,
.src-err,
.muted,
.feedback-txt {
  margin-top: 7px;
  font-size: var(--small);
  color: var(--text-muted);
  line-height: 1.65;
  overflow-wrap: anywhere;
}
.src-actions {
  margin-top: 12px;
}
.src-err {
  color: var(--status-danger);
}
.auth-row {
  display: grid;
  gap: 12px;
}
@media (max-width: 1100px) {
  .form-row .select,
  .form-row input {
    width: 184px;
  }
  .seg-control button {
    padding: 0 7px;
  }
}
@media (max-width: 880px) {
  .settings-grid {
    grid-template-columns: minmax(0, 1fr);
  }
  .form-row .select {
    flex: 1;
    min-width: 144px;
    max-width: 230px;
  }
}
</style>
