/**
 * Pagination utilities for CLI list commands.
 */

export interface PaginationInfo {
  page: number;
  totalPages?: number;
  totalCount?: number;
  hasNext: boolean;
  hasPrevious: boolean;
}

export function extractPagination(response: unknown, currentPage: number): PaginationInfo {
  if (!response || typeof response !== 'object') {
    return { page: currentPage, hasNext: false, hasPrevious: currentPage > 1 };
  }

  const obj = response as Record<string, unknown>;
  // DRF pages carry count/next/previous; v2 page mode carries total/page_count.
  const count = typeof obj.count === 'number' ? obj.count : typeof obj.total === 'number' ? obj.total : undefined;
  const pageCount = typeof obj.page_count === 'number' ? obj.page_count : undefined;
  const next = obj.next != null || (pageCount !== undefined && currentPage < pageCount);
  const previous = obj.previous != null;
  const totalPages =
    typeof obj.total_pages === 'number'
      ? obj.total_pages
      : pageCount !== undefined
        ? pageCount
        : count && typeof obj.page_size === 'number'
        ? Math.ceil(count / obj.page_size)
        : undefined;

  return {
    page: currentPage,
    totalPages,
    totalCount: count,
    hasNext: next,
    hasPrevious: previous,
  };
}

export function formatPaginationInfo(info: PaginationInfo): string {
  const parts: string[] = [`Page ${info.page}`];
  if (info.totalPages) parts[0] += ` of ${info.totalPages}`;
  if (info.totalCount !== undefined) parts.push(`Total: ${info.totalCount}`);
  if (info.hasNext) parts.push('(more results available)');
  return parts.join('  |  ');
}
