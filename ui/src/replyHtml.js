import DOMPurify from 'dompurify';

// Keep links clickable. Rendering a reply must not fetch resources.
export const replyHtml = html => DOMPurify.sanitize(html, {
  USE_PROFILES: {html: true},
  FORBID_TAGS: ['img', 'picture', 'video', 'audio', 'source', 'track', 'style', 'form', 'input'],
  FORBID_ATTR: ['style', 'src', 'srcset', 'poster', 'background', 'ping']
});
