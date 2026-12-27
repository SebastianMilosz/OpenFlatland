#include "entity_vision.hpp"
#include "physics_body.hpp"

#include <algorithm>
#include <cmath>

using namespace codeframe;

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
EntityVision::EntityVision( codeframe::ObjectNode* parent ) :
    Object( "Vision", parent ),
    DrawRays         ( this, "DrawRays"         , false                 , cPropertyInfo().Kind(KIND_LOGIC).Description("DrawRays") ),
    RaysCnt          ( this, "RaysCnt"          , 100U                  , cPropertyInfo().Kind(KIND_NUMBER).Description("RaysCnt"), nullptr, std::bind(&EntityVision::SetRaysCnt, this, std::placeholders::_1) ),
    RaysSize         ( this, "RaysSize"         , 100U                  , cPropertyInfo().Kind(KIND_NUMBER).Description("RaysSize") ),
    RaysStartingAngle( this, "RaysStartingAngle", -45                   , cPropertyInfo().Kind(KIND_NUMBER).Description("RaysStartingAngle"), nullptr, std::bind(&EntityVision::SetRaysStartingAngle, this, std::placeholders::_1) ),
    RaysEndingAngle  ( this, "RaysEndingAngle"  ,  45                   , cPropertyInfo().Kind(KIND_NUMBER).Description("RaysEndingAngle"), nullptr, std::bind(&EntityVision::SetRaysEndingAngle, this, std::placeholders::_1) ),
    VisionVector     ( this, "VisionVector"     , thrust::host_vector<RayData>(), cPropertyInfo().Kind(KIND_VECTOR_THRUST_HOST, KIND_RAY_DATA).Description("VisionVector"), std::bind(&EntityVision::GetConstVisionVector, this), nullptr, std::bind(&EntityVision::GetVisionVector, this) ),
    DangerVector     ( this, "DangerVector"     , thrust::host_vector<float>()  , cPropertyInfo().Kind(KIND_VECTOR_THRUST_HOST, KIND_REAL).Description("Danger seen by every ray, 0..1"), std::bind(&EntityVision::GetConstDangerVector, this), nullptr, std::bind(&EntityVision::GetDangerVector, this) ),
    MechanismVector  ( this, "MechanismVector"  , thrust::host_vector<float>()  , cPropertyInfo().Kind(KIND_VECTOR_THRUST_HOST, KIND_REAL).Description("Moving part seen by every ray: boulder 0.25, gate and sweeper 0.5, door 0.75, plate 1"), std::bind(&EntityVision::GetConstMechanismVector, this), nullptr, std::bind(&EntityVision::GetMechanismVector, this) )
{
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
EntityVision::EntityVision( const EntityVision& other ) :
    Object( other ),
    DrawRays( other.DrawRays ),
    RaysCnt ( other.RaysCnt ),
    RaysSize( other.RaysSize ),
    RaysStartingAngle( other.RaysStartingAngle ),
    RaysEndingAngle( other.RaysEndingAngle ),
    VisionVector( other.VisionVector ),
    DangerVector( other.DangerVector ),
    MechanismVector( other.MechanismVector )
{
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
EntityVision::~EntityVision()
{
    m_visionVector.clear();
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EntityVision::CastRays(b2World& world, const b2Vec2& p1)
{
    StartFrame();

    unsigned int rayLength  ((unsigned int)RaysSize);
    unsigned int rayCntLimit((unsigned int)RaysCnt);
    float        rotation(getRotation().asRadians());
    volatile uint32_t fixture = 0U;

    int rayAngleStart((int)RaysStartingAngle);
    int rayAngleEnd((int)RaysEndingAngle);

    float currentRayAngle( TO_RADIAN( (std::min(rayAngleStart,rayAngleEnd)) ) ); //
    float rayAngleStep( TO_RADIAN((std::abs(std::max(rayAngleStart,rayAngleEnd) - std::min(rayAngleStart,rayAngleEnd))) / (float)rayCntLimit) );

    b2Vec2 p2;

    for ( unsigned int ray = 0U; ray < rayCntLimit; ray++ )
    {
        //calculate points of ray
        p2 = p1 + rayLength * b2Vec2( std::sin((-currentRayAngle-rotation)), std::cos((-currentRayAngle-rotation)) );

        // Each ray starts clean, a miss must not reuse the previous hit
        m_rayCastCallback.Reset();
        fixture = 0U;

        world.RayCast( &m_rayCastCallback, p1, p2 );

        if ( m_rayCastCallback.WasHit() == true )
        {
            p2 = m_rayCastCallback.HitPoint();
            fixture = m_rayCastCallback.Fixture();
        }

        AddRay( EntityVision::Ray( p1, p2, fixture ) );
        m_mechanismDataVector.push_back( m_rayCastCallback.WasHit() ? m_rayCastCallback.Tag() : 0.0F );
        currentRayAngle += rayAngleStep;
    }

#ifdef ENTITY_VISION_DEBUG
    p2 = p1 + b2Vec2( std::sin(-rotation), std::cos(-rotation) );
    AddDirectionRay( EntityVision::Ray( p1, p2, 0 ) );
#endif // ENTITY_VISION_DEBUG

    EndFrame();
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EntityVision::StartFrame()
{
    m_visionVector.clear();
    m_visionDataVector.clear();
    m_dangerDataVector.clear();
    m_mechanismDataVector.clear();
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EntityVision::AddRay(EntityVision::Ray ray)
{
    m_visionVector.emplace_back( ray );
    m_visionDataVector.push_back( RayData( (ray.P2-ray.P1).Length(), ray.Fixture ) );
    m_dangerDataVector.push_back( DangerSignal( ray.Fixture ) );
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EntityVision::setPosition(sf::Vector2f position)
{
    sf::Transformable::setPosition(position);
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EntityVision::setRotation(sf::Angle angle)
{
    sf::Transformable::setRotation(angle);
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
#ifdef ENTITY_VISION_DEBUG
void EntityVision::AddDirectionRay(EntityVision::Ray ray)
{
}
#endif // ENTITY_VISION_DEBUG

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EntityVision::SetRaysCnt(const unsigned int cnt)
{
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EntityVision::EndFrame()
{
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
const thrust::host_vector<RayData>& EntityVision::GetConstVisionVector() const
{
    return m_visionDataVector;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
thrust::host_vector<RayData>& EntityVision::GetVisionVector()
{
    return m_visionDataVector;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EntityVision::SetRaysStartingAngle(const int value)
{
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EntityVision::SetRaysEndingAngle(const int value)
{
}

/*****************************************************************************/
/**
  * @brief Red over green and blue: a hazard gives 1, walls (white), food
  *        (green), creatures (blue) and a miss give 0
 **
******************************************************************************/
float EntityVision::DangerSignal(const uint32_t fixture)
{
    const float red   = (float)((fixture >> 24U) & 0xFFU);
    const float green = (float)((fixture >> 16U) & 0xFFU);
    const float blue  = (float)((fixture >>  8U) & 0xFFU);

    return std::clamp((red - std::fmax(green, blue)) / 255.0F, 0.0F, 1.0F);
}
