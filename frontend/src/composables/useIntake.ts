import { ref } from 'vue'
import { api } from '@/services/api'
import type { MediaItem } from '@/types/api'

export type ImportKind = 'local' | 'url'
export type Placement = 'ref' | 'target'

type ImportError = { source: string; error: string }
const video = /\.(mp4|mkv|webm|mov|avi|m4v|flv|wmv|ts|mpg|mpeg)$/i

export function useIntake(accept: (items: MediaItem[]) => void | Promise<void>) {
  const busy = ref('')
  const notice = ref('')
  const error = ref('')
  const kind = ref<ImportKind>()
  const picker = ref<HTMLInputElement>()
  function reset() {
    notice.value = error.value = ''
  }
  function closeImport() {
    kind.value = undefined
    reset()
  }
  function open(type: ImportKind) {
    reset()
    kind.value = type
  }
  async function run(input: File[] | string, recursive = false) {
    if (busy.value) return
    reset()
    const items: MediaItem[] = []
    const errors: ImportError[] = []
    try {
      if (typeof input === 'string') {
        const raw = input.trim().replace(/^"(.*)"$/, '$1')
        if (!raw) return
        busy.value = kind.value === 'local' ? '正在索引本機影片…' : '正在解析網址…'
        const result =
          kind.value === 'local'
            ? await api.importLocal(video.test(raw) ? { paths: [raw] } : { directory: raw, recursive })
            : await api.importUrls(raw.split(/[\s,]+/).filter(Boolean), true)
        items.push(...result.imported)
        errors.push(...result.errors)
      } else {
        for (const [i, file] of input.entries()) {
          busy.value = '上傳中 ' + (i + 1) + ' / ' + input.length + ' · ' + file.name
          if (!file.type.startsWith('video/') && !video.test(file.name)) {
            errors.push({ source: file.name, error: '請選擇影片檔案' })
            continue
          }
          try {
            items.push(await api.uploadMedia(file))
          } catch (e: any) {
            errors.push({ source: file.name, error: e.response?.data?.detail || '上傳失敗，請檢查檔案' })
          }
        }
      }
      if (items.length) {
        kind.value = undefined
        notice.value = '已匯入 ' + items.length + ' 支影片'
        await accept(items)
      }
      if (errors.length) {
        const first = errors[0]
        error.value = errors.length + ' 項匯入失敗 · ' + first.source + ' · ' + first.error
      } else if (!items.length) error.value = '找不到可用影片，請確認路徑或檔案格式。'
    } catch (e: any) {
      error.value = e.response?.data?.detail || '無法匯入，請確認內容及服務連線後重試。'
    } finally {
      busy.value = ''
    }
  }
  function onChange() {
    if (!picker.value?.files) return
    const files = Array.from(picker.value.files)
    picker.value.value = ''
    if (files.length) run(files)
  }
  return { busy, notice, error, kind, picker, reset, run, onChange, open, closeImport }
}
