<script setup lang="ts">
import { ref, watch } from 'vue'
import { FileVideo } from 'lucide-vue-next'
import { api } from '@/services/api'

const props = withDefaults(defineProps<{ mediaId?: string | null; iconSize?: number }>(), {
  mediaId: null,
  iconSize: 14,
})

const failed = ref(false)
watch(
  () => props.mediaId,
  () => {
    failed.value = false
  }
)
</script>

<template>
  <div class="mthumb">
    <img
      v-if="mediaId && !failed"
      :src="api.thumbnailUrl(mediaId)"
      alt=""
      loading="lazy"
      draggable="false"
      @error="failed = true"
    />
    <FileVideo v-else :size="iconSize" class="mthumb-icon" />
  </div>
</template>

<style scoped>
.mthumb {
  position: relative;
  display: flex;
  align-items: center;
  justify-content: center;
  overflow: hidden;
  background: var(--bg-stage);
  border-radius: var(--radius-xs);
  box-shadow: inset 0 0 0 1px var(--border-subtle);
  flex-shrink: 0;
}

.mthumb img {
  width: 100%;
  height: 100%;
  object-fit: cover;
  display: block;
}

.mthumb-icon {
  color: var(--text-faint);
}
</style>
