#include "HeldBlockRenderer.h"
#include "Block.h"
#include "Game.h"
#include "Inventory.h"
#include "Graphics.h"
#include "Camera.h"
#include "ExtMath.h"
#include "Event.h"
#include "Entity.h"
#include "Model.h"
#include "Options.h"

cc_bool HeldBlockRenderer_Show;
#if CC_BUILD_FPU_MODE >= CC_FPU_MODE_REDUCED
static BlockID held_block;
static struct Entity held_entity;
static struct Matrix held_blockProj;

static cc_bool held_animating, held_breaking, held_swinging;
static float held_swingY;
static float held_time, held_period = 0.25f;
static BlockID held_lastBlock;

/* Arm inertia / sway */
static float sway_lastYaw, sway_lastPitch;
static float sway_yaw, sway_pitch;       /* current lag, in degrees */
static cc_bool sway_init;

#define SWAY_STRENGTH   0.6f   /* how much of the camera turn is picked up as lag */
#define SWAY_RETURN     10.0f  /* how fast it settles back (per second) */
#define SWAY_MAX_DEG    45.0f  /* clamp on lag  was 12.0f*/
#define SWAY_POS_SCALE  0.025f /* view-space units per degree of lag */
// #define SWAY_ROT_SCALE  1.0f   /* degrees of arm rotation per degree of lag */

static Vec3 sway_lastPos;
static Vec3 sway_move;   /* position lag in view space: x = right, y = up, z = back */

#define MOVE_STRENGTH  0.15f  /* lag per block moved; steady lag while walking ≈ speed * this / MOVE_RETURN */
#define MOVE_RETURN    8.0f   /* how fast the lag settles (per second) */
#define MOVE_MAX_XZ    1.15f  /* max lag sideways / forwards (view-space units) */
#define MOVE_MAX_Y     1.10f  /* max lag vertically */
#define MOVE_Y_SCALE   0.6f   /* vertical movement counts less than horizontal */

static float SwaySoftLimit(float v) {
	return SWAY_MAX_DEG * v / (SWAY_MAX_DEG + Math_AbsF(v));
}

/* Since not using Entity_SetModel, which normally automatically does this */
static void SetHeldModel(struct Model* model) {
#ifdef CC_BUILD_CONSOLE
	static int maxVertices;
	if (model->maxVertices <= maxVertices) return;

	maxVertices = model->maxVertices;
	Gfx_DeleteDynamicVb(&held_entity.ModelVB);
#endif
}
/*
static void HeldBlockRenderer_Sway(float delta) {
	struct Entity* p = &Entities.CurPlayer->Base;
	float dYaw, dPitch, k;

	if (!sway_init) {
		sway_lastYaw = p->Yaw; sway_lastPitch = p->Pitch;
		sway_yaw = 0; sway_pitch = 0;
		sway_init = true;
	}

	dYaw = p->Yaw - sway_lastYaw;
	if (dYaw >  180.0f) dYaw -= 360.0f;
	if (dYaw < -180.0f) dYaw += 360.0f;
	dPitch = p->Pitch - sway_lastPitch;
	if (dPitch >  180.0f) dPitch -= 360.0f;
	if (dPitch < -180.0f) dPitch += 360.0f;

	sway_lastYaw = p->Yaw; sway_lastPitch = p->Pitch;

	sway_yaw   -= dYaw   * SWAY_STRENGTH;
	sway_pitch -= dPitch * SWAY_STRENGTH;

	k = delta * SWAY_RETURN; if (k > 1.0f) k = 1.0f;
	sway_yaw   -= sway_yaw   * k;
	sway_pitch -= sway_pitch * k;

	Math_Clamp(sway_yaw,   -SWAY_MAX_DEG, SWAY_MAX_DEG);
	Math_Clamp(sway_pitch, -SWAY_MAX_DEG, SWAY_MAX_DEG);

	// Position only: no rotation, the arm keeps facing the camera the same way
	held_entity.Position.x += sway_yaw   * SWAY_POS_SCALE;
	held_entity.Position.y -= sway_pitch * SWAY_POS_SCALE;

	held_entity.Position.z += (Math_AbsF(sway_yaw) + Math_AbsF(sway_pitch)) * 0.003f;
}*/

static void HeldBlockRenderer_Sway(float delta) {
	struct Entity* p = &Entities.CurPlayer->Base;
	float dYaw, dPitch, k;
	float dx, dy, dz, yawRad, pitchRad, sinY, cosY, sinP, cosP, right, up, fwd;

	if (!sway_init) {
		sway_lastYaw = p->Yaw; sway_lastPitch = p->Pitch;
		sway_yaw = 0; sway_pitch = 0;
		sway_lastPos = p->Position;
		sway_move.x = 0; sway_move.y = 0; sway_move.z = 0;
		sway_init = true;
	}

	/* ---- camera angle sway ---- */
	dYaw = p->Yaw - sway_lastYaw;
	if (dYaw >  180.0f) dYaw -= 360.0f;
	if (dYaw < -180.0f) dYaw += 360.0f;
	dPitch = p->Pitch - sway_lastPitch;
	if (dPitch >  180.0f) dPitch -= 360.0f;
	if (dPitch < -180.0f) dPitch += 360.0f;
	sway_lastYaw = p->Yaw; sway_lastPitch = p->Pitch;

	sway_yaw   -= dYaw   * SWAY_STRENGTH;
	sway_pitch -= dPitch * SWAY_STRENGTH;

	k = delta * SWAY_RETURN; if (k > 1.0f) k = 1.0f;
	sway_yaw   -= sway_yaw   * k;
	sway_pitch -= sway_pitch * k;

	Math_Clamp(sway_yaw,   -SWAY_MAX_DEG, SWAY_MAX_DEG);
	Math_Clamp(sway_pitch, -SWAY_MAX_DEG, SWAY_MAX_DEG);

	/* ---- player movement lag ---- */
	dx = p->Position.x - sway_lastPos.x;
	dy = p->Position.y - sway_lastPos.y;
	dz = p->Position.z - sway_lastPos.z;
	sway_lastPos = p->Position;

	/* Teleport / respawn: ignore the jump instead of flinging the hand */
	if (dx * dx + dy * dy + dz * dz > 9.0f) { dx = 0; dy = 0; dz = 0; }

	/* Vertical movement counts less than horizontal (applied in world space) */
	dy *= MOVE_Y_SCALE;

	/* Project world movement onto the camera's right / up / forward axes */
	yawRad   = p->Yaw   * MATH_DEG2RAD;
	pitchRad = p->Pitch * MATH_DEG2RAD;
	sinY = Math_SinF(yawRad);   cosY = Math_CosF(yawRad);
	sinP = Math_SinF(pitchRad); cosP = Math_CosF(pitchRad);

	right = dx * cosY + dz * sinY;
	up    = dx * (sinY * sinP) + dy * cosP + dz * (-cosY * sinP);
	fwd   = dx * (sinY * cosP) + dy * (-sinP) + dz * (-cosY * cosP);

	/* Hand lags behind: opposite to movement. View forward is -z, so lagging back is +z */
	sway_move.x -= right * MOVE_STRENGTH;
	sway_move.y -= up    * MOVE_STRENGTH;
	sway_move.z += fwd   * MOVE_STRENGTH;

	k = delta * MOVE_RETURN; if (k > 1.0f) k = 1.0f;
	sway_move.x -= sway_move.x * k;
	sway_move.y -= sway_move.y * k;
	sway_move.z -= sway_move.z * k;

	Math_Clamp(sway_move.x, -MOVE_MAX_XZ, MOVE_MAX_XZ);
	Math_Clamp(sway_move.y, -MOVE_MAX_Y,  MOVE_MAX_Y);
	Math_Clamp(sway_move.z, -MOVE_MAX_XZ, MOVE_MAX_XZ);

	/* ---- apply (position only) ---- */
	held_entity.Position.x += sway_yaw   * SWAY_POS_SCALE + sway_move.x;
	held_entity.Position.y -= sway_pitch * SWAY_POS_SCALE;
	held_entity.Position.y += sway_move.y;
	held_entity.Position.z += sway_move.z;
}

/* where the hand sits relative to the held block (view space: x right, y up, z towards you) */
#define HAND_OFFSET_X   0.10f
#define HAND_OFFSET_Y  -0.12f
#define HAND_OFFSET_Z   0.25f

static void HeldBlockRenderer_RenderModel(void) {
	struct Model* model;

	Gfx_SetFaceCulling(true);
	Gfx_SetDepthTest(false);
	/* Gfx_SetDepthWrite(false); */
	/* TODO: Need to properly reallocate per model VB here */

	if (Blocks.Draw[held_block] == DRAW_GAS) {
		model = Entities.CurPlayer->Base.Model;
		SetHeldModel(model);
		Vec3_Set(held_entity.ModelScale, 1.0f, 1.0f, 1.0f);

		Model_RenderArm(model, &held_entity);
		Gfx_SetAlphaTest(false);
	}
	else {
		/* hand holding the block: same held_entity, so same sway / lag / animation */
		struct Model* human = Entities.CurPlayer->Base.Model;
		if (human->DrawArm) {
			Vec3 pos = held_entity.Position;
			SetHeldModel(human);
			Vec3_Set(held_entity.ModelScale, 1.0f, 1.0f, 1.0f);
			held_entity.Position.x += HAND_OFFSET_X;
			held_entity.Position.y += HAND_OFFSET_Y;
			held_entity.Position.z += HAND_OFFSET_Z;

			Model_RenderArm(human, &held_entity);
			Gfx_SetAlphaTest(false);
			held_entity.Position = pos;
		}

		model = Models.Block;
		SetHeldModel(model);
		Vec3_Set(held_entity.ModelScale, 0.4f, 0.4f, 0.4f);

		Gfx_SetupAlphaState(Blocks.Draw[held_block]);
		Model_Render(model, &held_entity);
		Gfx_RestoreAlphaState(Blocks.Draw[held_block]);
	}

	Gfx_SetDepthTest(true);
	/* Gfx_SetDepthWrite(true); */
	Gfx_SetFaceCulling(false);
}

static void SetMatrix(void) {
	struct Entity* p = &Entities.CurPlayer->Base;
	struct Matrix lookAt;
	Vec3 eye = { 0,0,0 }; eye.y = Entity_GetEyeHeight(p);

	Matrix_Translate(&lookAt, -eye.x, -eye.y, -eye.z);
	Matrix_Mul(&Gfx.View, &lookAt, &Camera.TiltM);
}

static void ResetHeldState(void) {
	/* Based off details from http://pastebin.com/KFV0HkmD (Thanks goodlyay!) */
        struct Entity* p = &Entities.CurPlayer->Base;
	Vec3 eye = { 0,0,0 }; eye.y = Entity_GetEyeHeight(p);
	held_entity.Position = eye;

	held_entity.Yaw   = -45.0f; held_entity.RotY = -45.0f;
	held_entity.Pitch = 0.0f;   held_entity.RotX = 0.0f;
	held_entity.ModelBlock   = held_block;

	held_entity.Position.x -= Camera.BobbingHor;
	held_entity.Position.y -= Camera.BobbingVer;
	held_entity.Position.z -= Camera.BobbingHor;

	held_entity.SkinType     = p->SkinType;
	held_entity.TextureId    = p->TextureId;
	held_entity.NonHumanSkin = p->NonHumanSkin;
	held_entity.uScale       = p->uScale;
	held_entity.vScale       = p->vScale;
}

static void SetBaseOffset(void) {
	cc_bool sprite = Blocks.Draw[held_block] == DRAW_SPRITE;
	Vec3 normalOffset = { 0.56f, -0.72f, -0.72f };
	Vec3 spriteOffset = { 0.46f, -0.52f, -0.72f };
	Vec3 offset = sprite ? spriteOffset : normalOffset;

	Vec3_AddBy(&held_entity.Position, &offset);
	if (!sprite && Blocks.Draw[held_block] != DRAW_GAS) {
		float height = Blocks.MaxBB[held_block].y - Blocks.MinBB[held_block].y;
		held_entity.Position.y += 0.2f * (1.0f - height);
	}
}

static void OnProjectionChanged(void* obj) {
	float fov = 70.0f * MATH_DEG2RAD;
	float aspectRatio = (float)Game.Width / (float)Game.Height;
	Gfx_CalcPerspectiveMatrix(&held_blockProj, fov, aspectRatio, (float)Game_ViewDistance);
}

/* Based off incredible gifs from (Thanks goodlyay!)
	https://dl.dropboxusercontent.com/s/iuazpmpnr89zdgb/slowBreakTranslate.gif
	https://dl.dropboxusercontent.com/s/z7z8bset914s0ij/slowBreakRotate1.gif
	https://dl.dropboxusercontent.com/s/pdq79gkzntquld1/slowBreakRotate2.gif
	https://dl.dropboxusercontent.com/s/w1ego7cy7e5nrk1/slowBreakFull.gif

	https://github.com/ClassiCube/ClassicalSharp/wiki/Dig-animation-details
*/
static void HeldBlockRenderer_DigAnimation(void) {
	float sinHalfCircle, sinHalfCircleWeird;
	float t, sqrtLerpPI;

	t = held_time / held_period;
	sinHalfCircle = Math_SinF(t * MATH_PI);
	sqrtLerpPI    = Math_SqrtF(t) * MATH_PI;

	held_entity.Position.x -= Math_SinF(sqrtLerpPI)     * 0.4f;
	held_entity.Position.y += Math_SinF(sqrtLerpPI * 2) * 0.2f;
	held_entity.Position.z -= sinHalfCircle            * 0.2f;

	sinHalfCircleWeird = Math_SinF(t * t * MATH_PI);
	held_entity.RotY  -= Math_SinF(sqrtLerpPI) * 80.0f;
	held_entity.Yaw   -= Math_SinF(sqrtLerpPI) * 80.0f;
	held_entity.RotX  += sinHalfCircleWeird    * 20.0f;
}

static void HeldBlockRenderer_ResetAnim(cc_bool setLastHeld, float period) {
	held_time = 0.0f; held_swingY = 0.0f;
	held_animating = false; held_swinging = false;
	held_period = period;
	if (setLastHeld) { held_lastBlock = Inventory_SelectedBlock; }
}

static PackedCol HeldBlockRenderer_GetCol(struct Entity* entity) {
	struct Entity* player;
	PackedCol col;
	float adjPitch, t, scale;

	player = &Entities.CurPlayer->Base;
	col    = player->VTABLE->GetCol(player);

	/* Adjust pitch so angle when looking straight down is 0. */
	adjPitch = player->Pitch - 90.0f;
	if (adjPitch < 0.0f) adjPitch += 360.0f;

	/* Adjust color so held block is brighter when looking straight up */
	t     = Math_AbsF(adjPitch - 180.0f) / 180.0f;
	scale = Math_Lerp(0.9f, 0.7f, t);
	return PackedCol_Scale(col, scale);
}

void HeldBlockRenderer_ClickAnim(cc_bool digging) {
	/* TODO: timing still not quite right, rotate2 still not quite right */
	HeldBlockRenderer_ResetAnim(true, digging ? 0.35 : 0.25);
	held_swinging  = false;
	held_breaking  = digging;
	held_animating = true;
	/* Start place animation at bottom of cycle */
	if (!digging) held_time = held_period / 2;
}

static void DoSwitchBlockAnim(void* obj) {
	if (held_swinging) {
		/* Like graph -sin(x) : x=0.5 and x=2.5 have same y values,
		   but increasing x causes y to change in opposite directions */
		if (held_time > held_period * 0.5f) {
			held_time = held_period - held_time;
		}
	} else {
		if (held_block == Inventory_SelectedBlock) return;
		HeldBlockRenderer_ResetAnim(false, 0.25);
		held_animating = true;
		held_swinging = true;
	}
}

static void OnBlockChanged(void* obj, IVec3 coords, BlockID old, BlockID now) {
	if (now == BLOCK_AIR) return;
	HeldBlockRenderer_ClickAnim(false);
}

static void DoAnimation(float delta, float lastSwingY) {
	float t;
	if (!held_animating) return;

	if (held_swinging || !held_breaking) {
		t = held_time / held_period;
		held_swingY = -0.4f * Math_SinF(t * MATH_PI);
		held_entity.Position.y += held_swingY;

		if (held_swinging) {
			/* i.e. the block has gone to bottom of screen and is now returning back up. 
			   At this point we switch over to the new held block. */
			if (held_swingY > lastSwingY) held_lastBlock = held_block;
			held_block = held_lastBlock;
			held_entity.ModelBlock = held_block;
		}
	} else {
		HeldBlockRenderer_DigAnimation();
	}
	
	held_time += delta;
	if (held_time > held_period) {
		HeldBlockRenderer_ResetAnim(true, 0.25f);
	}
}

void HeldBlockRenderer_Render(float delta) {
	float lastSwingY;
	struct Matrix view;
	if (!HeldBlockRenderer_Show) return;

	lastSwingY  = held_swingY;
	held_swingY = 0.0f;
	held_block  = Inventory_SelectedBlock;
	view = Gfx.View;

	Gfx_LoadMatrix(MATRIX_PROJ, &held_blockProj);
	SetMatrix();

	ResetHeldState();
	DoAnimation(delta, lastSwingY);
	HeldBlockRenderer_Sway(delta);
	SetBaseOffset();
	if (!Camera.Active->isThirdPerson) HeldBlockRenderer_RenderModel();

	Gfx.View = view;
	Gfx_LoadMatrix(MATRIX_PROJ, &Gfx.Projection);
}


static void OnContextLost(void* obj) {
	Gfx_DeleteDynamicVb(&held_entity.ModelVB);
}

static const struct EntityVTABLE heldEntity_VTABLE = {
	NULL, NULL, NULL, HeldBlockRenderer_GetCol,
	NULL, NULL
};
static void OnInit(void) {
	Entity_Init(&held_entity);
	held_entity.VTABLE  = &heldEntity_VTABLE;
	held_entity.NoShade = true;

	HeldBlockRenderer_Show = Options_GetBool(OPT_SHOW_BLOCK_IN_HAND, true);
	held_lastBlock         = Inventory_SelectedBlock;

	Event_Register_(&GfxEvents.ProjectionChanged, NULL, OnProjectionChanged);
	Event_Register_(&UserEvents.HeldBlockChanged, NULL, DoSwitchBlockAnim);
	Event_Register_(&UserEvents.BlockChanged,     NULL, OnBlockChanged);
	Event_Register_(&GfxEvents.ContextLost,       NULL, OnContextLost);
}
#else
void HeldBlockRenderer_ClickAnim(cc_bool digging) { }
void HeldBlockRenderer_Render(float delta) { }

static void OnInit(void) { }
#endif

struct IGameComponent HeldBlockRenderer_Component = {
	OnInit /* Init  */
};
