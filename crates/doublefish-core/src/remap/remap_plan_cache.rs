//! Port of src/DoubleFish.Core/Remap/RemapPlanCache.cs.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock};

use super::remap_eye_request::RemapEyeRequest;
use super::remap_map_builder;
use super::remap_plan::RemapPlan;
use super::theater_geometry::TheaterGeometry;
use super::{Error, Result};
use crate::CancellationToken;

/// (height, circular) of the Theater picture a map was built for.
type TheaterKey = Option<(i32, bool)>;

struct Entry {
    request: RemapEyeRequest,
    theater: TheaterKey,
    plan: Arc<RemapPlan>,
}

/// Keeps the most recently used remap maps, so that rendering another frame with the same
/// geometry (scrubbing through the clip, changing only the colour, toggling back to earlier
/// values) does not rebuild them.
///
/// A map is identified by its [`RemapEyeRequest`], which compares by value: two requests with the
/// same lens numbers, angles, sizes and mask give the same map. Any change of geometry is a
/// different request and builds a new map; the least recently used ones are dropped.
///
/// **Bounds.** At most `max_plan_count` maps and at most `max_total_bytes` of map memory are
/// kept, whichever is reached first. The newest map is always kept, even when it alone is larger
/// than the byte limit.
///
/// Safe to use from several threads. Two threads that ask for the same new map at the same moment
/// may both build it; both results are then held until the bounds drop one.
pub struct RemapPlanCache {
    /// Most recently used first.
    entries: Mutex<VecDeque<Entry>>,
    max_plan_count: i32,
    max_total_bytes: i64,
}

impl RemapPlanCache {
    /// Creates a cache that keeps at most `max_plan_count` maps (one map is one eye) and at most
    /// `max_total_bytes` of `RemapPlan::memory_bytes`.
    pub fn new(max_plan_count: i32, max_total_bytes: i64) -> Result<RemapPlanCache> {
        Error::throw_if_less_than(i64::from(max_plan_count), 1, "maxPlanCount")?;
        Error::throw_if_less_than(max_total_bytes, 0, "maxTotalBytes")?;
        Ok(RemapPlanCache { entries: Mutex::new(VecDeque::new()), max_plan_count, max_total_bytes })
    }

    /// `RemapPlanCache.ForPreviews`: the cache used by preview rendering: room for the two eyes of
    /// four different geometries, within 512 MB. (A 960 pixel preview eye needs at most 7 MB, a
    /// full 4096 pixel eye at most 134 MB.)
    pub fn for_previews() -> &'static RemapPlanCache {
        static CACHE: OnceLock<RemapPlanCache> = OnceLock::new();
        CACHE.get_or_init(|| RemapPlanCache::new(8, 512 * 1024 * 1024).expect("valid bounds"))
    }

    /// Largest number of maps kept.
    pub fn max_plan_count(&self) -> i32 {
        self.max_plan_count
    }

    /// Largest total map memory kept, in bytes.
    pub fn max_total_bytes(&self) -> i64 {
        self.max_total_bytes
    }

    /// Number of maps held right now.
    pub fn count(&self) -> usize {
        self.lock().len()
    }

    /// Returns the map for a request, building it when it is not in the cache. The token stops a
    /// build in progress.
    pub fn get_or_build(&self, request: &RemapEyeRequest, cancellation_token: &CancellationToken) -> Result<Arc<RemapPlan>> {
        self.get_or_build_theater(request, None, cancellation_token)
    }

    /// The same for the map of a Theater picture (`theater` given) or of an eye (`None`).
    pub fn get_or_build_theater(
        &self,
        request: &RemapEyeRequest,
        theater: Option<&TheaterGeometry>,
        cancellation_token: &CancellationToken,
    ) -> Result<Arc<RemapPlan>> {
        let theater_key: TheaterKey = theater.map(|theater| (theater.height(), theater.circular()));

        if let Some(cached) = self.take(request, theater_key) {
            return Ok(cached);
        }

        // Built outside the lock: it takes up to some tenths of a second and
        // must not hold up requests for other maps.
        let built = Arc::new(match theater {
            None => remap_map_builder::build(request, 0, cancellation_token)?,
            Some(theater) => remap_map_builder::build_theater(request, theater, cancellation_token)?,
        });

        let mut entries = self.lock();
        entries.push_front(Entry { request: request.clone(), theater: theater_key, plan: Arc::clone(&built) });
        self.drop_least_recently_used_beyond_the_bounds(&mut entries);
        Ok(built)
    }

    /// The cached map of a request (not a Theater map), moved to the front of the list; `None`
    /// when it is not cached.
    pub fn try_take(&self, request: &RemapEyeRequest) -> Option<Arc<RemapPlan>> {
        self.take(request, None)
    }

    fn take(&self, request: &RemapEyeRequest, theater: TheaterKey) -> Option<Arc<RemapPlan>> {
        let mut entries = self.lock();
        let index = entries.iter().position(|entry| entry.request == *request && entry.theater == theater)?;
        let entry = entries.remove(index)?;
        let plan = Arc::clone(&entry.plan);
        entries.push_front(entry);
        Some(plan)
    }

    fn drop_least_recently_used_beyond_the_bounds(&self, entries: &mut VecDeque<Entry>) {
        let mut total_bytes: i64 = entries.iter().map(|entry| entry.plan.memory_bytes()).sum();

        while entries.len() > 1 && (entries.len() > self.max_plan_count as usize || total_bytes > self.max_total_bytes) {
            if let Some(last) = entries.pop_back() {
                total_bytes -= last.plan.memory_bytes();
            }
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, VecDeque<Entry>> {
        // A panic while the list was held leaves it usable: every change is a whole push or pop.
        self.entries.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}
