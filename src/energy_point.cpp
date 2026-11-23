#include "energy_point.hpp"
#include "entity_shell.hpp"

#include <algorithm>

using namespace codeframe;

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
EnergyPoint::EnergyPoint( const std::string& name, const codeframe::Point2D<int>& position ) :
    ConstElement( name ),
    Position ( this, "Pos"      , Point2D<int>( position ), cPropertyInfo().Kind( KIND_2DPOINT ).Description("Position") ),
    Energy   ( this, "Energy"   , 0.0F                    , cPropertyInfo().Kind( KIND_REAL    ).Description("Energy") ),
    MaxEnergy( this, "MaxEnergy", 500.0F                  , cPropertyInfo().Kind( KIND_REAL    ).Description("MaxEnergy") ),
    GrowRate ( this, "GrowRate" , 0.5F                    , cPropertyInfo().Kind( KIND_REAL    ).Description("Energy added per step") ),
    m_eaten( false )
{
    b2CircleShape* shape = new b2CircleShape();
    shape->m_p.Set(0, 0);
    shape->m_radius = SENSOR_RADIUS/sDescriptor::PIXELS_IN_METER;

    GetDescriptor().Shape = shape;
    GetDescriptor().BodyDef.position = b2Vec2(
                                              (float)position.X()/sDescriptor::PIXELS_IN_METER,
                                              (float)position.Y()/sDescriptor::PIXELS_IN_METER
                                             );
    GetDescriptor().BodyDef.type       = b2_staticBody;
    GetDescriptor().BodyDef.userData   = (void*)this;
    GetDescriptor().FixtureDef.shape    = GetDescriptor().Shape;
    GetDescriptor().FixtureDef.isSensor = true; // creatures pass through, vision rays still see it
    GetDescriptor().Color               = sf::Color::Green;

    m_shape.setFillColor(sf::Color::Green);
    UpdateShape();
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EnergyPoint::UpdateShape()
{
    const float maxEnergy = std::max((float)MaxEnergy, 1.0F);
    const float fill      = std::clamp((float)Energy / maxEnergy, 0.0F, 1.0F);
    const float radius    = MIN_RADIUS + (SENSOR_RADIUS - MIN_RADIUS) * fill;

    m_shape.setRadius(radius);
    m_shape.setOrigin({radius, radius});
    m_shape.setPosition({(float)Position.GetConstValue().X(), (float)Position.GetConstValue().Y()});
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void EnergyPoint::draw( sf::RenderTarget& target, sf::RenderStates states ) const
{
    target.draw(m_shape, states);
}

/*****************************************************************************/
/**
  * @brief Grow when untouched, give all energy to the first creature touching it
 **
******************************************************************************/
void EnergyPoint::synchronize( b2Body& body )
{
    if (m_eaten == true)
    {
        return;
    }

    Energy = std::min((float)Energy + (float)GrowRate, (float)MaxEnergy);

    for (b2ContactEdge* edge = body.GetContactList(); edge != nullptr; edge = edge->next)
    {
        if (edge->contact->IsTouching() == false)
        {
            continue;
        }

        PhysicsBody* otherBody = static_cast<PhysicsBody*>( edge->other->GetUserData() );
        EntityShell* shell     = dynamic_cast<EntityShell*>( otherBody );

        if ((EntityShell*)nullptr != shell)
        {
            EntityEnergy& entityEnergy = shell->Energy();
            entityEnergy.Energy = (float)entityEnergy.Energy + (float)Energy;
            Energy  = 0.0F;
            m_eaten = true;
            break;
        }
    }

    UpdateShape();
}
