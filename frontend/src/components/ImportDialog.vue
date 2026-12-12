<script setup lang="ts">
import { ref } from 'vue'
import StudioDialog from './StudioDialog.vue'
import type { ImportKind } from '@/composables/useIntake'
defineProps<{ kind: ImportKind; destination: string; busy: string; error: string }>()
const emit = defineEmits<{ close: []; submit: [value: string, recursive: boolean] }>()
const draft = ref('')
const recursive = ref(true)
</script>

<template>
  <StudioDialog
    :title="(kind === 'url' ? '貼上網址' : '匯入本機路徑') + ' · ' + destination"
    :busy="!!busy"
    @close="emit('close')"
  >
    <form @submit.prevent="emit('submit', draft, recursive)">
      <div v-if="kind === 'url'" class="form-row">
        <label
          >影片網址
          <textarea
            autofocus
            class="textarea"
            v-model="draft"
            rows="4"
            placeholder="每行貼上一個 YouTube、Bilibili 或影片直連網址"
            @keydown.ctrl.enter.prevent.stop="emit('submit', draft, false)"
          />
        </label>
        <p>需要登入時，可在「來源與設定」管理網站授權。</p>
      </div>
      <div v-else class="form-row">
        <label
          >影片或資料夾路徑
          <input autofocus class="input" v-model="draft" placeholder="例如 D:\Videos\clip.mp4" />
        </label>
        <label class="inline"><input type="checkbox" v-model="recursive" />包含子資料夾</label>
        <p>直接讀取本機檔案與同名字幕，不會複製影片。</p>
      </div>
      <div v-if="error" class="feedback" role="alert">{{ error }}</div>
      <div class="actions">
        <button type="button" class="btn btn-ghost" :disabled="!!busy" @click="emit('close')">取消</button>
        <button class="btn btn-primary" :disabled="!!busy || !draft.trim()">{{ busy || '匯入影片' }}</button>
      </div>
    </form>
  </StudioDialog>
</template>
<style scoped>
.form-row {
  display: grid;
  gap: 12px;
}
.input,
.textarea {
  margin-top: 8px;
}
p {
  color: var(--text-muted);
  font-size: var(--small);
}
.actions {
  margin-top: 24px;
  justify-content: flex-end;
}
</style>
